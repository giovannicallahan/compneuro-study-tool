"""3D view builds for every single-curve model and every sweepable parameter."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pytest
from models.registry import all_records
from models.surface_view import build_surface, has_surface, N_SWEEP, N_X

CASES = [(r, p.name) for r in all_records() if has_surface(r) for p in r.params]


def test_seventeen_models_have_a_surface():
    assert sum(has_surface(r) for r in all_records()) == 17


@pytest.mark.parametrize("rec,sweep", CASES, ids=lambda v: getattr(v, "id", v))
def test_surface_is_finite(rec, sweep):
    params = {p.name: p.default for p in rec.params}
    for theme in ("dark", "light"):
        fig = build_surface(rec, params, sweep, theme)
        z = np.asarray(fig.data[0].z, dtype=float)
        assert z.shape == (N_SWEEP, N_X)
        assert np.isfinite(z).all(), f"{rec.id}/{sweep}: non-finite surface"
        assert len(fig.data) == 2
