"""
models/registry.py — Central model registry.

Every model is a ModelRecord.  The generic layout and callbacks read from
this registry; there is no per-model layout or callback code.

Route:  /model/<id>
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ParamSpec:
    """One slider / parameter."""
    name: str            # Python kwarg name
    symbol: str          # e.g. "α"
    label: str           # plain-language label shown in the UI
    min: float
    max: float
    default: float
    step: float
    unit: str            # empty string if dimensionless
    plain_meaning: str   # one sentence: what this number represents
    up_effect: str       # one sentence: "when you raise it you see …"
    down_effect: str | None = None  # optional; shown when slider moves below default


@dataclass
class EquationStep:
    """One step in the step-by-step equation reveal."""
    latex: str           # the equation so far (MathJax)
    narration: str       # what this term adds, in plain words


@dataclass
class ModelRecord:
    # ── Identity ───────────────────────────────────────────────────────────
    id: str
    name: str
    family: str          # e.g. "Perception and psychophysics"
    level: str           # "intro" | "intermediate" | "advanced"
    cogviz_id: str | None   # matches CogViz model_id if applicable

    # ── Plain-language intro (shown before any symbols) ────────────────────
    one_line: str
    question_it_answers: str   # one plain sentence: "What does X do?"
    everyday_example: str      # concrete, no jargon

    # ── Parameters ────────────────────────────────────────────────────────
    params: list[ParamSpec]

    # ── Simulation ────────────────────────────────────────────────────────
    # simulate(params_dict) -> dict of 1-D arrays; must include "x" and "y"
    simulate: Callable[[dict], dict]

    # ── Figure spec ────────────────────────────────────────────────────────
    x_label: str         # including unit if any
    y_label: str         # including unit if any

    # ── Step-by-step equation ──────────────────────────────────────────────
    equation_steps: list[EquationStep]

    # ── Assumptions / caveats ──────────────────────────────────────────────
    assumptions: list[str]
    when_not_to_use: list[str]

    # ── Check yourself (3 Q&A) ────────────────────────────────────────────
    check_yourself: list[dict]  # [{"q": "...", "a": "..."}, ...]

    # ── Go deeper (collapsed) ──────────────────────────────────────────────
    expert: str          # Markdown; derivation, fitting, variants

    # ── References (must be real) ─────────────────────────────────────────
    references: list[dict]  # [{"authors":…, "year":…, "title":…, "journal":…, "url":…}]

    # ── Presets ───────────────────────────────────────────────────────────
    # [{"label": "High noise", "params": {"alpha": 0.5, ...}}, ...]
    presets: list[dict] = field(default_factory=list)

    # ── Navigation ────────────────────────────────────────────────────────
    prerequisites: list[str] = field(default_factory=list)   # ids

    # ── How-to guide (filled from models/guides_*.py after registration) ──
    # {"what_for": str, "read_chart": str, "try_this": [str, str, str],
    #  "in_a_study": str, "common_mistake": str}
    guide: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Registry container
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, ModelRecord] = {}


def register(record: ModelRecord) -> ModelRecord:
    """Add a ModelRecord to the global registry.  Returns the record."""
    _REGISTRY[record.id] = record
    return record


def get(model_id: str) -> ModelRecord | None:
    """Return the ModelRecord for `model_id`, or None."""
    return _REGISTRY.get(model_id)


def all_records() -> list[ModelRecord]:
    """Return all registered models in insertion order."""
    return list(_REGISTRY.values())


def by_family() -> dict[str, list[ModelRecord]]:
    """Return models grouped by family name."""
    out: dict[str, list[ModelRecord]] = {}
    for rec in _REGISTRY.values():
        out.setdefault(rec.family, []).append(rec)
    return out


# ---------------------------------------------------------------------------
# Default parameter dict helper
# ---------------------------------------------------------------------------

def default_params(record: ModelRecord) -> dict[str, float]:
    return {p.name: p.default for p in record.params}


def clean_value(spec: ParamSpec, value) -> float:
    """One slider value made safe: a finite number inside the slider's range.

    The browser only ever sends values the slider allows, but a request can be
    written by hand. Anything that is not a finite number becomes the default;
    anything outside the range is pulled back to the nearest end.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return spec.default
    # A whole number of any length compares safely; only a float can be NaN or infinite.
    if isinstance(value, float) and not math.isfinite(value):
        return spec.default
    if value <= spec.min:
        return spec.min
    if value >= spec.max:
        return spec.max
    return float(value) if isinstance(value, int) and not isinstance(spec.default, int) else value


def clean_params(record: ModelRecord, values) -> dict[str, float]:
    """Slider values in the record's parameter order -> a safe params dict."""
    values = list(values)
    return {p.name: clean_value(p, values[i] if i < len(values) else None)
            for i, p in enumerate(record.params)}


# ---------------------------------------------------------------------------
# Import all model definitions (each file calls register())
# ---------------------------------------------------------------------------

from models import cogviz_models    # noqa: E402
from models import existing_models  # noqa: E402
from models import batch1_models    # noqa: E402
from models import batch2_models    # noqa: E402
from models import batch3_models    # noqa: E402

# Attach the how-to guides (plain data keyed by model id).
from models.guides_cogviz import GUIDES as _GUIDES_COGVIZ      # noqa: E402
from models.guides_existing import GUIDES as _GUIDES_EXISTING  # noqa: E402

for _gid, _guide in {**_GUIDES_COGVIZ, **_GUIDES_EXISTING}.items():
    if _gid in _REGISTRY:
        _REGISTRY[_gid].guide = _guide

# Attach "when you lower it" captions where a record does not define its own.
from models.down_effects import DOWN_EFFECTS as _DOWN_EFFECTS  # noqa: E402

for _rec in _REGISTRY.values():
    for _p in _rec.params:
        if not _p.down_effect:
            _p.down_effect = _DOWN_EFFECTS.get(f"{_rec.id}.{_p.name}")
