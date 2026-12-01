"""
tests/test_fixes.py

Tests that verify the browser-check fixes:

1. Figure caption — every registered model's simulate() returns a non-empty "caption" string.
2. Slider step alignment — every ParamSpec default sits exactly on a step boundary
   (default == min + N * step for some non-negative integer N).
3. Equation step ordering — step 1 (index 0) must not be the full equation; it must be
   shorter (fewer tokens) than the last step, confirming simplest-first ordering.
4. aria-label — every ParamSpec has a non-empty label field.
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
# 3. Equation step ordering — step 1 must not be the full equation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("record", _all_records(), ids=lambda r: r.id)
def test_equation_steps_simplest_first(record):
    """Step 1 (index 0) must not be longer than the last step (a rough proxy for
    'simplest first').  If a model has only one step, skip this check.
    """
    steps = record.equation_steps
    if len(steps) < 2:
        return  # nothing to compare

    first_len = len(steps[0].latex)
    last_len = len(steps[-1].latex)
    assert first_len <= last_len, (
        f"Model '{record.id}': step 1 latex (len={first_len}) is longer than the "
        f"last step (len={last_len}), suggesting steps are NOT in simplest-first order. "
        f"Step 1: {steps[0].latex!r}"
    )


# ---------------------------------------------------------------------------
# 4. aria-label — every ParamSpec must have a non-empty label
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
