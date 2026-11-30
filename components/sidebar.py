"""Navigation sidebar — accordion dropdown that persists across page changes."""

import dash_bootstrap_components as dbc
from dash import dcc, html

import config

_MODULE_ICONS = {
    "/neural-networks": "🧠",
    "/dynamical-systems": "⚡",
    "/bayesian": "🎲",
    "/reinforcement-learning": "🏆",
}


def make_sidebar(active_pathname: str) -> html.Div:
    """Build the sidebar with a dbc.Accordion for each module.

    Each module expands to show its sub-topic links.
    The accordion for the currently active module starts open.
    """
    accordion_items = []

    for route, name in config.ROUTES.items():
        is_active = active_pathname.startswith(route)
        icon = _MODULE_ICONS.get(route, "")
        subtopics = config.MODULE_SUBTOPICS.get(route, [])

        sub_links = [
            dcc.Link(
                st,
                href=route,
                className="sidebar-subtopic-link",
            )
            for st in subtopics
        ]

        accordion_items.append(
            dbc.AccordionItem(
                children=sub_links,
                title=f"{icon}  {name}",
                item_id=route,
            )
        )

    # Determine which accordion item to open
    active_item = None
    for route in config.ROUTES:
        if active_pathname.startswith(route):
            active_item = route
            break

    return html.Div(
        [
            # Brand / home link
            dcc.Link(
                [
                    html.H6("🧬 CompNeuro", className="mb-0 fw-bold"),
                    html.Small("Study Tool"),
                ],
                href="/",
                className="sidebar-brand",
            ),
            html.Div("Modules", className="sidebar-section-label"),
            dbc.Accordion(
                accordion_items,
                active_item=active_item,
                always_open=False,
                flush=True,
                className="sidebar",
            ),
        ],
        id="sidebar",
        style={"position": "sticky", "top": 0, "height": "100vh",
               "overflowY": "auto", "background": "#161b22",
               "borderRight": "1px solid #30363d"},
    )
