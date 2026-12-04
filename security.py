"""Limits that keep one visitor (or one script) from overwhelming the app.

- Request bodies are capped: a Dash callback request is a few kilobytes.
- Chart requests (the POSTs that run a simulation) are counted per visitor
  address over a sliding minute. Over the limit the visitor gets a 429 with a
  Retry-After header; the charts simply stop updating until the minute passes.
  Page files (scripts, styles, fonts) are not counted: they are cheap, browsers
  cache them, and a classroom shares one address.
- Slider values are cleaned in ``models.registry.clean_params`` before any
  simulation runs, so a forged request cannot ask for a huge or invalid value.

The counts live in memory, per gunicorn worker. That is enough to stop a single
script; a flood from many addresses is the host's job (Render's network edge).
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque

from flask import Response, request

MAX_BODY_BYTES = 64 * 1024
WINDOW_SECONDS = 60.0
# Chart requests per address per minute. Opening a model page makes about 11;
# a slider move makes 2 or 3. 600 leaves room for a class of 30 behind one address.
DEFAULT_LIMIT = 600


def _limit_from_env() -> int:
    try:
        n = int(os.environ.get("COMPNEURO_RATE_LIMIT", DEFAULT_LIMIT))
    except ValueError:
        return DEFAULT_LIMIT
    return n if n >= 1 else DEFAULT_LIMIT


PER_ADDRESS = _limit_from_env()
# A 3D surface redraw runs the simulation 27 times, so it counts for more.
SURFACE_COST = 5
MAX_TRACKED = 5000  # addresses remembered at once (bounds memory)

_ALLOWED_METHODS = {"GET", "HEAD", "POST", "OPTIONS"}


class SlidingWindow:
    """Counts hits per key over the last ``window`` seconds."""

    def __init__(self, limit: int, window: float = WINDOW_SECONDS, max_keys: int = MAX_TRACKED):
        self.limit, self.window, self.max_keys = limit, window, max_keys
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None, cost: int = 1) -> tuple[bool, float]:
        """Return (allowed, seconds until the next request would be allowed).

        ``cost`` is how many requests this one counts as.
        """
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._hits.get(key)
            if q is None:
                if len(self._hits) >= self.max_keys:
                    self._prune(now)
                q = self._hits[key] = deque()
            cutoff = now - self.window
            while q and q[0] <= cutoff:
                q.popleft()
            if q and len(q) + cost > self.limit:
                return False, max(0.0, q[0] + self.window - now)
            q.extend([now] * max(1, cost))
            return True, 0.0

    def _prune(self, now: float) -> None:
        cutoff = now - self.window
        for k in [k for k, q in self._hits.items() if not q or q[-1] <= cutoff]:
            del self._hits[k]
        if len(self._hits) >= self.max_keys:  # still full: forget the oldest half
            for k in sorted(self._hits, key=lambda k: self._hits[k][-1])[: self.max_keys // 2]:
                del self._hits[k]


def client_address() -> str:
    """The visitor's address as the host's proxy reports it.

    Render sits behind Cloudflare, which sets CF-Connecting-IP itself. The
    forwarded list is the fallback; its first entry can be forged by the sender,
    which lets a script dodge its own limit but never lowers anyone else's.
    """
    h = request.headers
    for name in ("CF-Connecting-IP", "True-Client-IP"):
        v = h.get(name, "").strip()
        if v:
            return v[:64]
    fwd = h.get("X-Forwarded-For", "").split(",")[0].strip()
    return (fwd or request.remote_addr or "unknown")[:64]


def init(server, limit: int | None = None) -> SlidingWindow:
    """Attach the limits to the Flask server. Returns the counter (for tests)."""
    server.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES
    window = SlidingWindow(PER_ADDRESS if limit is None else limit)

    @server.before_request
    def _guard():
        if request.method not in _ALLOWED_METHODS:
            return Response("Method not allowed.", status=405, mimetype="text/plain")
        if (request.content_length or 0) > MAX_BODY_BYTES:
            return Response("Request too large.", status=413, mimetype="text/plain")
        if request.method != "POST":
            return None
        body = request.get_json(silent=True)
        heavy = isinstance(body, dict) and "model-surf-" in str(body.get("output", ""))[:400]
        ok, wait = window.allow(client_address(), cost=SURFACE_COST if heavy else 1)
        if not ok:
            r = Response("Too many requests. Please wait a minute and try again.",
                         status=429, mimetype="text/plain")
            r.headers["Retry-After"] = str(int(wait) + 1)
            return r
        return None

    return window
