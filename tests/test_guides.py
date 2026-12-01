"""Every model has a complete how-to guide."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from models.registry import all_records

TEXT_KEYS = ("what_for", "read_chart", "in_a_study", "common_mistake")


@pytest.mark.parametrize("rec", all_records(), ids=lambda r: r.id)
def test_guide_complete(rec):
    g = rec.guide
    assert g, f"{rec.id} has no guide"
    for k in TEXT_KEYS:
        assert isinstance(g.get(k), str) and len(g[k]) >= 80, f"{rec.id}: {k} missing or too short"
    steps = g.get("try_this")
    assert isinstance(steps, list) and len(steps) == 3, f"{rec.id}: try_this needs 3 steps"
    assert all(isinstance(s, str) and len(s) >= 40 for s in steps)


@pytest.mark.parametrize("rec", all_records(), ids=lambda r: r.id)
def test_guide_names_real_controls(rec):
    """Each try_this step must mention at least one slider label or preset label of this model."""
    names = [p.label.lower() for p in rec.params] + [p["label"].lower() for p in rec.presets] + ["reset"]
    for step in rec.guide.get("try_this", []):
        assert any(n in step.lower() for n in names), f"{rec.id}: step names no control: {step[:60]}"


@pytest.mark.parametrize("rec", all_records(), ids=lambda r: r.id)
def test_every_param_has_down_effect(rec):
    for p in rec.params:
        assert p.down_effect and len(p.down_effect) >= 20, f"{rec.id}.{p.name} has no down_effect"
