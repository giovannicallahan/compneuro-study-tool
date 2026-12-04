"""
tests/test_app.py

Smoke tests for app startup and runtime correctness:

1. `import app` succeeds without errors.
2. render_model_page() builds a layout for every registered model without raising.
3. No two registered callbacks share the same (component_id, property) output pair
   — this would cause the 'Duplicate callback outputs' browser error that makes
   pages go blank.
"""

from __future__ import annotations

import sys
import os
from collections import Counter

import pytest

# Ensure the project root is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# 1 + 3: Import app and check for duplicate callback outputs
# ---------------------------------------------------------------------------

def test_app_imports_cleanly():
    """import app must not raise any exception."""
    import importlib
    # Reload in case a previous test already imported it
    if "app" in sys.modules:
        mod = sys.modules["app"]
    else:
        import app as mod
    assert mod is not None


def test_no_duplicate_callback_outputs():
    """Every (component_id, property) pair must appear in at most one callback output.

    If this test fails it means two callbacks write the same component property,
    which Dash serialises as 'Duplicate callback outputs' in the browser and
    causes pages to go blank.
    """
    import app  # noqa: F401 — registers all callbacks as a side-effect
    from dash._callback import GLOBAL_CALLBACK_LIST

    # Each entry in GLOBAL_CALLBACK_LIST has an 'outputs' attribute which is a
    # list of Output(component_id, component_property) objects.
    output_counts: Counter = Counter()
    for cb in GLOBAL_CALLBACK_LIST:
        outputs = cb.outputs if hasattr(cb, "outputs") else []
        # outputs may be a single Output or a list
        if not isinstance(outputs, list):
            outputs = [outputs]
        for out in outputs:
            # Out may be an Output object (has .component_id / .component_property)
            # or a dict-like structure depending on the Dash version.
            try:
                key = (out.component_id, out.component_property)
            except AttributeError:
                # Fallback for dict representation
                key = (out.get("id"), out.get("property"))
            output_counts[key] += 1

    duplicates = {k: v for k, v in output_counts.items() if v > 1}
    assert not duplicates, (
        f"Found {len(duplicates)} duplicate callback output(s):\n"
        + "\n".join(f"  {cid!r}.{prop!r} claimed by {n} callbacks"
                    for (cid, prop), n in sorted(duplicates.items()))
    )


# ---------------------------------------------------------------------------
# 2: Every model page builds without error
# ---------------------------------------------------------------------------

def test_every_model_page_builds():
    """render_model_page() must return an html.Div for every registered model id."""
    import traceback as _tb

    import app  # noqa: F401 — ensures all models are registered via registry import chain
    from models.registry import all_records
    from models.generic_layout import render_model_page
    from dash import html

    errors = []
    ids_checked = 0
    for rec in all_records():
        try:
            layout = render_model_page(rec.id)
        except Exception:
            # Capture the full traceback so the failure message shows the real cause
            errors.append(f"--- {rec.id} ---\n{_tb.format_exc()}")
            continue
        ids_checked += 1
        assert isinstance(layout, html.Div), (
            f"render_model_page('{rec.id}') returned {type(layout).__name__}, expected html.Div"
        )

    assert not errors, (
        f"{len(errors)} model page(s) failed to build:\n"
        + "\n".join(errors)
    )
    assert ids_checked > 0, "No models are registered — something is wrong with the registry import."


# ---------------------------------------------------------------------------
# 4: Figure layout differs between light and dark themes
# ---------------------------------------------------------------------------

def test_figure_layout_differs_between_themes():
    """The figure callback must produce different paper_bgcolor for 'dark' vs 'light'."""
    from components.dark_theme import apply_theme
    import plotly.graph_objects as go

    fig_dark = go.Figure()
    apply_theme(fig_dark, "dark")

    fig_light = go.Figure()
    apply_theme(fig_light, "light")

    dark_bg = fig_dark.layout.paper_bgcolor
    light_bg = fig_light.layout.paper_bgcolor

    assert dark_bg != light_bg, (
        f"paper_bgcolor is the same for dark ({dark_bg!r}) and light ({light_bg!r}) themes"
    )
    assert dark_bg == "#121c30", f"Expected dark paper_bgcolor '#121c30', got {dark_bg!r}"
    assert light_bg == "#ffffff", f"Expected light paper_bgcolor '#ffffff', got {light_bg!r}"


def test_home_page_builds_and_lists_every_model():
    """The home page must build and link to every registered model."""
    import app
    from models.registry import all_records

    layout = app._home_page()
    hrefs = set()

    def walk(node):
        href = getattr(node, "href", None)
        if isinstance(href, str) and href.startswith("/model/"):
            hrefs.add(href)
        children = getattr(node, "children", None)
        if isinstance(children, (list, tuple)):
            for child in children:
                walk(child)
        elif children is not None and not isinstance(children, str):
            walk(children)

    walk(layout)
    assert hrefs == {f"/model/{r.id}" for r in all_records()}
    filtered, _style = app._filter_home("drift", "", "")
    assert filtered


def test_security_headers_on_every_response():
    import app as app_module
    client = app_module.server.test_client()
    for path in ("/", "/model/hick_hyman", "/_dash-layout"):
        response = client.get(path)
        for name in app_module.SECURITY_HEADERS:
            assert name in response.headers, (path, name)
    csp = client.get("/").headers["Content-Security-Policy"]
    assert "object-src 'none'" in csp and "frame-ancestors 'self'" in csp


def test_model_charts_take_their_height_from_the_page():
    """A fixed figure height made charts spill over the sliders on phones."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    callbacks = (root / "models" / "generic_callbacks.py").read_text()
    assert "height=" not in callbacks
    layout = (root / "models" / "generic_layout.py").read_text()
    assert "responsive=True" in layout
    css = (root / "assets" / "style.css").read_text()
    assert ".fig-chart .dash-graph { overflow: hidden; }" in css


# ---------------------------------------------------------------------------
# Limits against misuse (security.py, models.registry.clean_params)
# ---------------------------------------------------------------------------

def test_slider_values_are_cleaned_before_simulating():
    """A hand-written request cannot push a parameter outside its slider."""
    from models.registry import all_records, clean_params, clean_value
    r = next(x for x in all_records() if x.params)
    p = r.params[0]
    assert clean_value(p, p.max + 1e12) == p.max
    assert clean_value(p, p.min - 1e12) == p.min
    for bad in (None, "9e99", float("nan"), float("inf"), True, [1], {"a": 1}):
        assert clean_value(p, bad) == p.default, bad
    assert clean_value(p, 10 ** 400) == p.max                # a number too long for a float
    assert clean_value(p, -(10 ** 400)) == p.min
    assert clean_params(r, [])[p.name] == p.default          # too few values
    huge = clean_params(r, [1e300] * (len(r.params) + 5))     # too many, all huge
    assert set(huge) == {q.name for q in r.params}
    assert all(q.min <= huge[q.name] <= q.max for q in r.params)


def test_every_model_survives_forged_slider_values():
    """Every figure callback answers quickly whatever values a request carries."""
    import time
    import numpy as np
    from models.registry import all_records, clean_params
    for r in all_records():
        if not r.params:
            continue
        for forged in ([1e300] * len(r.params), [-1e300] * len(r.params), ["x"] * len(r.params)):
            t0 = time.perf_counter()
            data = r.simulate(clean_params(r, forged))
            assert time.perf_counter() - t0 < 2.0, r.id
            assert np.all(np.isfinite(np.asarray(data.get("y", [0.0]), dtype=float))), r.id


def test_simulation_errors_do_not_reach_the_page():
    import pathlib
    src = (pathlib.Path(__file__).resolve().parent.parent / "models" / "generic_callbacks.py").read_text()
    assert "Simulation error" not in src and "{exc}" not in src


def test_rate_limit_counts_per_address_and_recovers():
    from security import SlidingWindow
    w = SlidingWindow(limit=3, window=60.0, max_keys=4)
    assert [w.allow("a", now=t)[0] for t in (0, 1, 2)] == [True, True, True]
    ok, wait = w.allow("a", now=3)
    assert not ok and 56 < wait <= 57
    assert w.allow("b", now=3)[0]                 # another visitor is not affected
    assert w.allow("a", now=61)[0]                # the minute has passed
    for i in range(50):                           # memory stays bounded
        w.allow(f"k{i}", now=100 + i)
    assert len(w._hits) <= 4


def test_too_many_requests_get_a_429_and_large_bodies_a_413():
    import flask
    import security
    srv = flask.Flask("limits")
    security.init(srv, limit=5)

    @srv.route("/", methods=["GET", "POST"])
    def _home():
        return "ok"

    c = srv.test_client()
    addr = {"CF-Connecting-IP": "203.0.113.9"}
    assert [c.post("/", headers=addr).status_code for _ in range(5)] == [200] * 5
    blocked = c.post("/", headers=addr)
    assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) >= 1
    assert c.get("/", headers=addr).status_code == 200      # page files are not counted
    assert c.post("/", headers={"CF-Connecting-IP": "203.0.113.10"}).status_code == 200
    other = {"CF-Connecting-IP": "203.0.113.11"}
    assert c.post("/", data=b"x" * (security.MAX_BODY_BYTES + 1), headers=other).status_code == 413
    assert c.open("/", method="TRACE", headers=other).status_code == 405
    # a 3D surface redraw counts as five requests
    surf = {"CF-Connecting-IP": "203.0.113.12"}
    body = {"output": "..model-surf-x.figure...model-surf-caption-x.children.."}
    assert c.post("/", json=body, headers=surf).status_code == 200
    assert c.post("/", json=body, headers=surf).status_code == 429


def test_rate_limit_setting_falls_back_when_invalid(monkeypatch):
    import security
    for bad in ("0", "-5", "many", ""):
        monkeypatch.setenv("COMPNEURO_RATE_LIMIT", bad)
        assert security._limit_from_env() == security.DEFAULT_LIMIT
    monkeypatch.setenv("COMPNEURO_RATE_LIMIT", "90")
    assert security._limit_from_env() == 90


def test_odd_callback_values_do_not_break_pages():
    import app as app_module
    for bad in (None, 5, ["/model/x"], {"a": 1}, "x" * 5000):
        page, _sidebar = app_module.render_page(bad, "dark")
        assert page is not None
    for bad in (None, 7, ["a"], "z" * 100000):
        app_module._filter_home(bad, "all", "all")


def test_no_code_runner_ships_with_the_app():
    """The old in-page Python editor ran visitor code on the server. It is gone."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    assert not (root / "components" / "code_editor.py").exists()
    for path in list(root.glob("*.py")) + list(root.glob("models/*.py")) + \
            list(root.glob("components/*.py")) + list(root.glob("modules/**/*.py")):
        text = path.read_text()
        assert "exec(" not in text and "eval(" not in text.replace("_eval(", ""), path
    assert "dash-ace" not in (root / "requirements.txt").read_text()


def test_keep_awake_job_has_no_repository_access():
    import pathlib
    wf = (pathlib.Path(__file__).resolve().parent.parent / ".github" / "workflows" / "keep-awake.yml").read_text()
    assert "permissions: {}" in wf and "secrets." not in wf and "uses:" not in wf
