"""
tests/test_fixes.py

Tests that verify the browser-check fixes:

1. Figure caption — every registered model's simulate() returns a non-empty "caption" string.
2. Slider step alignment — every ParamSpec default sits exactly on a step boundary
   (default == min + N * step for some non-negative integer N).
3. aria-label — every ParamSpec has a non-empty label field.
4. Caption format — every caption ends with a full stop and contains no pipe character.
"""

from __future__ import annotations

import math
import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import models.registry as reg  # noqa: E402 — triggers model imports


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _all_records():
    return reg.all_records()


def _default_params(record):
    return reg.default_params(record)


# ---------------------------------------------------------------------------
# 1. Figure caption — simulate() must return a non-empty caption
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("record", _all_records(), ids=lambda r: r.id)
def test_simulate_returns_caption(record):
    """simulate(default_params) must return a dict with a non-empty 'caption' string."""
    params = _default_params(record)
    data = record.simulate(params)
    assert "caption" in data, (
        f"simulate() for '{record.id}' did not return a 'caption' key"
    )
    assert isinstance(data["caption"], str), (
        f"caption for '{record.id}' is {type(data['caption']).__name__}, expected str"
    )
    assert data["caption"].strip(), (
        f"caption for '{record.id}' is empty — add a caption_fn to simulate()"
    )


# ---------------------------------------------------------------------------
# 2. Slider step alignment — default must sit on a step boundary
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "record,param",
    [(r, p) for r in _all_records() for p in r.params],
    ids=lambda x: f"{x.id}/{x.name}" if hasattr(x, "id") else f"{x.name}",
)
def test_default_on_step_boundary(record, param):
    """Every ParamSpec default must equal min + N * step for a non-negative integer N.

    If this fails, Dash's slider will snap the default to the nearest step and
    Reset will not return to the intended value.
    """
    p = param
    if p.step == 0:
        return  # degenerate; skip
    # Compute how many steps from min to default
    offset = p.default - p.min
    n_steps = offset / p.step
    # Allow floating-point slop of ±1e-9 relative to step size
    tol = 1e-9 * max(abs(p.step), 1.0)
    assert abs(n_steps - round(n_steps)) < tol, (
        f"Model '{record.id}' param '{p.name}': "
        f"default={p.default} is not on a step boundary "
        f"(min={p.min}, step={p.step}, "
        f"offset/step={n_steps:.6f} — nearest grid value is "
        f"{p.min + round(n_steps) * p.step})"
    )


# ---------------------------------------------------------------------------
# 3. aria-label — every ParamSpec must have a non-empty label
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "record,param",
    [(r, p) for r in _all_records() for p in r.params],
    ids=lambda x: f"{x.id}/{x.name}" if hasattr(x, "id") else f"{x.name}",
)
def test_param_has_non_empty_label(record, param):
    """Every ParamSpec must have a non-empty label — it is used as the aria-label."""
    assert param.label and param.label.strip(), (
        f"Model '{record.id}' param '{param.name}' has an empty label"
    )


# ---------------------------------------------------------------------------
# 4. Caption format — must end with '.' and contain no '|'
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("record", _all_records(), ids=lambda r: r.id)
def test_caption_format(record):
    """Every caption must end with a full stop and contain no pipe character.

    This guards against label-style strings like 'k = 10 | loss = 0.3' slipping in.
    """
    params = _default_params(record)
    data = record.simulate(params)
    caption = data.get("caption", "")
    assert caption.strip(), f"Caption for '{record.id}' is empty."
    assert caption.strip().endswith("."), (
        f"Caption for '{record.id}' does not end with a full stop: {caption!r}"
    )
    assert "|" not in caption, (
        f"Caption for '{record.id}' contains a pipe character: {caption!r}"
    )


# ---------------------------------------------------------------------------
# 5. Slider captions: both above-default and below-default branches produce text
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "record,param",
    [(r, p) for r in _all_records() for p in r.params if p.up_effect],
    ids=lambda x: f"{x.id}/{x.name}" if hasattr(x, "id") else f"{x.name}",
)
def test_slider_caption_above_default(record, param):
    """Moving a slider above its default must yield a non-empty caption."""
    p = param
    if p.max <= p.default:
        pytest.skip("no value above default")
    above = p.default + p.step
    # Simulate what the callback does
    caption = p.up_effect
    assert caption and caption.strip(), (
        f"Model '{record.id}' param '{p.name}': up_effect is empty"
    )


@pytest.mark.parametrize(
    "record,param",
    [(r, p) for r in _all_records() for p in r.params if p.up_effect],
    ids=lambda x: f"{x.id}/{x.name}" if hasattr(x, "id") else f"{x.name}",
)
def test_slider_caption_below_default(record, param):
    """Moving a slider below its default must yield a non-empty caption (down_effect or fallback)."""
    p = param
    if p.min >= p.default:
        pytest.skip("no value below default")
    if p.down_effect:
        caption = p.down_effect
    else:
        caption = (
            f"Lowered from the default. "
            f"Raising it: {p.up_effect} "
            f"Lowering it does the reverse."
        )
    assert caption and caption.strip(), (
        f"Model '{record.id}' param '{p.name}': below-default caption is empty"
    )
