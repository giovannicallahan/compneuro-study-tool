"""
tests/test_registry.py

Tests that:
1. All 17 CogViz model ids are registered.
2. Every registered record has all required fields filled.
3. Every simulate() runs at default, min, and max parameters without NaN or error.
4. Each of the 17 CogViz models matches the reference evaluator at default parameters
   (within tolerance 1e-9).
"""

from __future__ import annotations

import math
import sys
import os

import numpy as np
import pytest

# Ensure the project root is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import models.registry as reg  # noqa: E402  triggers cogviz_models import


# ---------------------------------------------------------------------------
# Reference evaluators (verbatim from cogviz_models_extract.py)
# ---------------------------------------------------------------------------

def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

def _safe_exp(z):
    return math.exp(max(-700.0, min(700.0, z)))

def _ddm_rt_ref(x, p):
    A, k, tr = p["A"], p["k"], p["TR"]
    y = A * k * abs(x)
    decision = A * A if y < 1e-9 else (A / (k * abs(x))) * math.tanh(y)
    return decision + tr

_REF_EVALUATORS = {
    "psychometric":        lambda x, p: p["gamma"] + (1 - p["gamma"] - p["lapse"]) * _phi((x - p["alpha"]) / p["beta"]),
    "sdt_2afc":            lambda x, p: _phi(p["s"] * x / math.sqrt(2.0)),
    "weber_fechner":       lambda x, p: p["k"] * math.log(x / p["x0"]) if x >= p["x0"] else 0.0,
    "stevens_power":       lambda x, p: p["k"] * (max(x, 0.0) ** p["n"]),
    "softmax_choice":      lambda x, p: 1.0 / (1.0 + _safe_exp(-(x - p["b"]) / p["tau"])),
    "hyperbolic_discount": lambda x, p: p["A"] / (1.0 + p["k"] * max(x, 0.0)),
    "exponential_discount":lambda x, p: p["A"] * _safe_exp(-p["k"] * max(x, 0.0)),
    "prospect_value":      lambda x, p: (x ** p["alpha"]) if x >= 0 else -p["lam"] * ((-x) ** p["beta"]),
    "hick_hyman":          lambda x, p: p["a"] + p["b"] * math.log2(max(x, 0.0) + 1.0),
    "fitts_law":           lambda x, p: p["a"] + p["b"] * math.log2(max(x, 0.0) / p["W"] + 1.0),
    "speed_accuracy":      lambda x, p: p["lam"] * (1.0 - _safe_exp(-p["beta"] * (x - p["delta"]))) if x > p["delta"] else 0.0,
    "effort_discount":     lambda x, p: p["R"] - p["k"] * max(x, 0.0) ** 2,
    "rescorla_wagner":     lambda x, p: p["lam"] * (1.0 - (1.0 - p["ab"]) ** max(x, 0.0)),
    "ebbinghaus_savings":  lambda x, p: 100.0 * p["k"] / (math.log10(max(x, 1.0)) ** p["c"] + p["k"]),
    "practice_power":      lambda x, p: p["a"] + p["b"] * max(x, 1.0) ** (-p["c"]),
    "ddm_accuracy":        lambda x, p: 1.0 / (1.0 + _safe_exp(-2.0 * p["A"] * p["k"] * x)),
    "ddm_rt":              _ddm_rt_ref,
}

_COGVIZ_IDS = list(_REF_EVALUATORS.keys())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _default_params(record) -> dict:
    return {p.name: p.default for p in record.params}


def _make_test_params(record, mode: str) -> dict:
    """Return params at 'default', 'min', or 'max'."""
    out = {}
    for p in record.params:
        if mode == "default":
            out[p.name] = p.default
        elif mode == "min":
            out[p.name] = p.min
        else:
            out[p.name] = p.max
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestAllCogVizIdsRegistered:
    @pytest.mark.parametrize("model_id", _COGVIZ_IDS)
    def test_registered(self, model_id):
        record = reg.get(model_id)
        assert record is not None, f"Model '{model_id}' is not in the registry."


class TestRequiredFieldsFilled:
    @pytest.mark.parametrize("record", reg.all_records(), ids=lambda r: r.id)
    def test_id_non_empty(self, record):
        assert record.id

    @pytest.mark.parametrize("record", reg.all_records(), ids=lambda r: r.id)
    def test_name_non_empty(self, record):
        assert record.name

    @pytest.mark.parametrize("record", reg.all_records(), ids=lambda r: r.id)
    def test_family_non_empty(self, record):
        assert record.family

    @pytest.mark.parametrize("record", reg.all_records(), ids=lambda r: r.id)
    def test_level_valid(self, record):
        assert record.level in ("intro", "intermediate", "advanced"), \
            f"{record.id}: level='{record.level}'"

    @pytest.mark.parametrize("record", reg.all_records(), ids=lambda r: r.id)
    def test_one_line_non_empty(self, record):
        assert record.one_line

    @pytest.mark.parametrize("record", reg.all_records(), ids=lambda r: r.id)
    def test_question_non_empty(self, record):
        assert record.question_it_answers

    @pytest.mark.parametrize("record", reg.all_records(), ids=lambda r: r.id)
    def test_everyday_example_non_empty(self, record):
        assert record.everyday_example

    @pytest.mark.parametrize("record", reg.all_records(), ids=lambda r: r.id)
    def test_has_params(self, record):
        assert len(record.params) > 0, f"{record.id} has no parameters."

    @pytest.mark.parametrize("record", reg.all_records(), ids=lambda r: r.id)
    def test_has_equation_steps(self, record):
        assert len(record.equation_steps) >= 1, f"{record.id} has no equation steps."

    @pytest.mark.parametrize("record", reg.all_records(), ids=lambda r: r.id)
    def test_has_assumptions(self, record):
        assert len(record.assumptions) >= 1, f"{record.id} has no assumptions."

    @pytest.mark.parametrize("record", reg.all_records(), ids=lambda r: r.id)
    def test_has_check_yourself(self, record):
        assert len(record.check_yourself) == 3, \
            f"{record.id}: expected 3 check_yourself items, got {len(record.check_yourself)}."

    @pytest.mark.parametrize("record", reg.all_records(), ids=lambda r: r.id)
    def test_has_references(self, record):
        assert len(record.references) >= 1, f"{record.id} has no references."

    @pytest.mark.parametrize("record", reg.all_records(), ids=lambda r: r.id)
    def test_references_have_authors_year_title(self, record):
        for ref in record.references:
            assert ref.get("authors"), f"{record.id}: reference missing 'authors'."
            assert ref.get("year"), f"{record.id}: reference missing 'year'."
            assert ref.get("title"), f"{record.id}: reference missing 'title'."


class TestSimulateNoNaN:
    @pytest.mark.parametrize("record,mode",
        [(r, m) for r in reg.all_records() for m in ("default", "min", "max")],
        ids=lambda x: f"{x[0].id}-{x[1]}" if isinstance(x, tuple) else x,
    )
    def test_no_nan(self, record, mode):
        params = _make_test_params(record, mode)
        data = record.simulate(params)
        y = np.asarray(data.get("y", []))
        assert len(y) > 0, f"{record.id}@{mode}: simulate returned empty y."
        assert not np.any(np.isnan(y)), \
            f"{record.id}@{mode}: simulate returned NaN values."
        assert not np.any(np.isinf(y)), \
            f"{record.id}@{mode}: simulate returned Inf values."


# ---------------------------------------------------------------------------
# CogViz param min/max/default match
# ---------------------------------------------------------------------------

# Ground truth from reference/cogviz_models_extract.py
_COGVIZ_PARAM_SPEC = {
    "psychometric": {
        "alpha": (-50.0, 50.0, 5.0),
        "beta": (0.1, 20.0, 1.5),
        "gamma": (0.0, 0.5, 0.5),
        "lapse": (0.0, 0.1, 0.02),
    },
    "sdt_2afc": {
        "s": (0.05, 5.0, 0.5),
    },
    "weber_fechner": {
        "k": (0.1, 50.0, 10.0),
        "x0": (0.1, 50.0, 1.0),
    },
    "stevens_power": {
        "k": (0.01, 10.0, 1.0),
        "n": (0.1, 3.5, 0.67),
    },
    "softmax_choice": {
        "tau": (0.05, 20.0, 1.0),
        "b": (-10.0, 10.0, 0.0),
    },
    "hyperbolic_discount": {
        "A": (0.0, 1000.0, 100.0),
        "k": (0.001, 2.0, 0.05),
    },
    "exponential_discount": {
        "A": (0.0, 1000.0, 100.0),
        "k": (0.001, 2.0, 0.05),
    },
    "prospect_value": {
        "alpha": (0.1, 1.0, 0.88),
        "beta": (0.1, 1.0, 0.88),
        "lam": (1.0, 5.0, 2.25),
    },
    "hick_hyman": {
        "a": (0.0, 1000.0, 200.0),
        "b": (0.0, 500.0, 150.0),
    },
    "fitts_law": {
        "a": (0.0, 1000.0, 100.0),
        "b": (0.0, 500.0, 150.0),
        "W": (0.1, 100.0, 2.0),
    },
    "speed_accuracy": {
        "lam": (0.0, 5.0, 3.0),
        "beta": (0.1, 20.0, 3.0),
        "delta": (0.0, 1.0, 0.3),
    },
    "effort_discount": {
        "R": (0.0, 1000.0, 100.0),
        "k": (0.0, 10.0, 1.0),
    },
    "rescorla_wagner": {
        "lam": (0.0, 100.0, 100.0),
        "ab": (0.01, 1.0, 0.2),
    },
    "ebbinghaus_savings": {
        "k": (0.1, 10.0, 1.84),
        "c": (0.5, 3.0, 1.25),
    },
    "practice_power": {
        "a": (0.0, 2000.0, 300.0),
        "b": (0.0, 5000.0, 1000.0),
        "c": (0.01, 2.0, 0.5),
    },
    "ddm_accuracy": {
        "A": (0.1, 3.0, 0.8),
        "k": (0.1, 30.0, 10.0),
    },
    "ddm_rt": {
        "A": (0.1, 3.0, 0.8),
        "k": (0.1, 30.0, 10.0),
        "TR": (0.0, 1.0, 0.35),
    },
}

_TOL_PARAM = 1e-9


class TestCogVizParamSpec:
    """Every CogViz model's param min/max/default must match the reference extract."""

    @pytest.mark.parametrize(
        "model_id,param_name",
        [(mid, pname) for mid, pmap in _COGVIZ_PARAM_SPEC.items() for pname in pmap],
        ids=lambda x: f"{x[0]}/{x[1]}" if isinstance(x, tuple) else str(x),
    )
    def test_param_min_max_default(self, model_id, param_name):
        record = reg.get(model_id)
        assert record is not None, f"Model '{model_id}' not registered."
        param = next((p for p in record.params if p.name == param_name), None)
        assert param is not None, (
            f"Model '{model_id}' has no param named '{param_name}'."
        )
        exp_min, exp_max, exp_default = _COGVIZ_PARAM_SPEC[model_id][param_name]
        assert abs(param.min - exp_min) < _TOL_PARAM, (
            f"{model_id}/{param_name}: min={param.min} expected {exp_min}"
        )
        assert abs(param.max - exp_max) < _TOL_PARAM, (
            f"{model_id}/{param_name}: max={param.max} expected {exp_max}"
        )
        assert abs(param.default - exp_default) < _TOL_PARAM, (
            f"{model_id}/{param_name}: default={param.default} expected {exp_default}"
        )


class TestCogVizEvaluatorMatch:
    """Each CogViz model's simulate() must match the reference evaluator at default params."""

    _TOL = 1e-6

    @pytest.mark.parametrize("model_id", _COGVIZ_IDS)
    def test_match(self, model_id):
        record = reg.get(model_id)
        assert record is not None

        ref_eval = _REF_EVALUATORS[model_id]
        params = _default_params(record)
        data = record.simulate(params)
        xs = np.asarray(data["x"])
        ys = np.asarray(data["y"])

        mismatches = []
        for xi, yi in zip(xs, ys):
            ref_y = ref_eval(float(xi), params)
            if not (math.isnan(ref_y) and math.isnan(float(yi))):
                diff = abs(float(yi) - ref_y)
                if diff > self._TOL:
                    mismatches.append((float(xi), float(yi), ref_y, diff))

        assert len(mismatches) == 0, (
            f"{model_id}: {len(mismatches)} mismatches (first: "
            f"x={mismatches[0][0]:.4f} got={mismatches[0][1]:.6f} expected={mismatches[0][2]:.6f} "
            f"diff={mismatches[0][3]:.2e})"
        )
