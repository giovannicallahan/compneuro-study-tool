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
