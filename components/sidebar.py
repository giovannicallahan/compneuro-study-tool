"""Navigation sidebar — accordion + theme toggle."""

import dash_bootstrap_components as dbc
from dash import dcc, html, Input, Output

import config
from models.registry import by_family


def make_sidebar(active_pathname: str) -> html.Div:
    """Build the sidebar: brand, theme toggle, model families, legacy module links."""

    # ── Model browser: one accordion item per family ───────────────────────
    families = by_family()
    accordion_items = []

    for fam_name, records in families.items():
        model_links = [
            dcc.Link(
                rec.name,
                href=f"/model/{rec.id}",
                className="sidebar-subtopic-link",
            )
            for rec in records
        ]
        # Determine if any model in this family is active
        is_active = any(active_pathname == f"/model/{rec.id}" for rec in records)
        accordion_items.append(
            dbc.AccordionItem(
                children=model_links,
                title=fam_name,
                item_id=fam_name,
            )
        )

    # Determine which accordion item to open
    active_item = None
    if active_pathname.startswith("/model/"):
        model_id = active_pathname[len("/model/"):]
        for fam_name, records in families.items():
            if any(rec.id == model_id for rec in records):
                active_item = fam_name
                break

    # Also handle legacy module routes
    _legacy_routes = {
        "/neural-networks": "Neural Networks",
        "/dynamical-systems": "Dynamical Systems",
        "/bayesian": "Bayesian Models",
        "/reinforcement-learning": "Reinforcement Learning",
    }
    legacy_links = []
    for route, name in _legacy_routes.items():
        style_extra = {"fontWeight": "700", "color": "var(--accent)"} if active_pathname == route else {}
        legacy_links.append(
            dcc.Link(
                name,
                href=route,
                className="sidebar-subtopic-link",
                style=style_extra,
            )
        )

    return html.Div(
        [
            # Brand / home link
            dcc.Link(
                [
                    html.H6("CompNeuro", className="mb-0 fw-bold",
                            style={"letterSpacing": "0.02em"}),
                    html.Small("Study Tool"),
                ],
                href="/",
                className="sidebar-brand",
            ),
            # Theme toggle
            html.Div(
                [
                    html.Span("Theme", style={"fontSize": "0.72rem", "color": "var(--muted)",
                                              "marginRight": "0.5rem"}),
                    dbc.Switch(
                        id="theme-toggle",
                        value=False,
                        label="Light",
                        style={"fontSize": "0.72rem"},
                    ),
                ],
                style={"padding": "0.5rem 1rem", "borderBottom": "1px solid var(--border)",
                       "display": "flex", "alignItems": "center"},
            ),
            # Model families
            html.Div("Models", className="sidebar-section-label"),
            dbc.Accordion(
                accordion_items,
                active_item=active_item,
                always_open=False,
                flush=True,
                className="sidebar",
            ),
            # Legacy modules
            html.Div("Legacy modules", className="sidebar-section-label"),
            html.Div(legacy_links),
        ],
        id="sidebar",
    )
