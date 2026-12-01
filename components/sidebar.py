"""Navigation sidebar — accordion + theme toggle."""

import dash_bootstrap_components as dbc
from dash import dcc, html

from models.registry import by_family


def make_sidebar(active_pathname: str) -> html.Div:
    """Build the sidebar: brand, theme toggle, model families accordion."""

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
        ],
        id="sidebar",
    )
