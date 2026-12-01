"""CompNeuro Study Tool — Dash application entry point."""

import os

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, State, dcc, html

import config

# ---------------------------------------------------------------------------
# App initialisation
# ---------------------------------------------------------------------------
app = dash.Dash(
    __name__,
    external_stylesheets=[getattr(dbc.themes, config.THEME)],
    external_scripts=[config.MATHJAX_CDN],
    suppress_callback_exceptions=True,
    title=config.APP_TITLE,
)
server = app.server  # expose WSGI server for gunicorn if needed

# ---------------------------------------------------------------------------
# Top-level layout
# ---------------------------------------------------------------------------
app.layout = dbc.Container(
    fluid=True,
    style={"backgroundColor": "#0f1117", "minHeight": "100vh", "padding": 0},
    children=[
        dcc.Location(id="url", refresh=False),
        dcc.Store(id="theme-store", storage_type="local", data="dark"),
        # Dummy sink for the theme clientside callback (Store.modified_timestamp is read-only)
        html.Div(id="theme-sink", style={"display": "none"}),
        # Mobile top-nav (hidden on ≥576 px via CSS)
        html.Div([
            dcc.Link(
                html.Span("CompNeuro", style={"fontWeight": "700",
                                              "color": "var(--text)"}),
                href="/",
            ),
            dbc.Button("Menu", id="sidebar-open-btn", size="sm",
                       color="secondary", outline=True,
                       style={"fontSize": "0.8rem"}),
        ], className="top-nav-bar"),
        # Mobile offcanvas sidebar
        dbc.Offcanvas(
            id="sidebar-offcanvas",
            is_open=False,
            placement="start",
            className="offcanvas-sidebar",
            title="CompNeuro",
            children=[],  # filled by callback
        ),
        dbc.Row(
            [
                # Sidebar column — rendered by callback so it stays current
                dbc.Col(
                    id="sidebar-col",
                    children=[],
                    width=2,
                    className="p-0",
                    style={"minHeight": "100vh"},
                ),
                # Main content column
                dbc.Col(
                    id="page-content",
                    children=[],
                    width=10,
                    className="py-4 px-5",
                    style={"backgroundColor": "var(--bg)", "minHeight": "100vh"},
                ),
            ],
            className="g-0",
        ),
    ],
)

# ---------------------------------------------------------------------------
# Register callbacks
# ---------------------------------------------------------------------------
def _register_all_callbacks():
    # Legacy module callbacks (kept for the old module routes)
    from modules.neural_networks import callbacks as nn_cb
    from modules.dynamical_systems import callbacks as ds_cb
    from modules.bayesian import callbacks as bay_cb
    from modules.reinforcement_learning import callbacks as rl_cb

    nn_cb.register(app)
    ds_cb.register(app)
    bay_cb.register(app)
    rl_cb.register(app)

    # Generic model page callbacks (one set for all /model/<id> pages)
    from models.generic_callbacks import register as reg_generic
    reg_generic(app)


_register_all_callbacks()

# ---------------------------------------------------------------------------
# Light/dark mode: clientside callback reads the store and sets html class.
# Uses a separate dummy output so there is no store→store loop.
# ---------------------------------------------------------------------------
app.clientside_callback(
    """function(theme) {
        if (theme === 'light') {
            document.documentElement.classList.add('theme-light');
        } else {
            document.documentElement.classList.remove('theme-light');
        }
        return '';
    }""",
    Output("theme-sink", "children"),
    Input("theme-store", "data"),
)

# ---------------------------------------------------------------------------
# Top-level routing callback
# ---------------------------------------------------------------------------
@app.callback(
    Output("page-content", "children"),
    Output("sidebar-col", "children"),
    Input("url", "pathname"),
)
def render_page(pathname):
    from components.sidebar import make_sidebar

    path = pathname or "/"
    sidebar = make_sidebar(path)

    # Generic model page  /model/<id>
    if path.startswith("/model/"):
        model_id = path[len("/model/"):]
        from models.generic_layout import render_model_page
        return render_model_page(model_id), sidebar

    # Legacy module pages
    if path == "/neural-networks":
        from modules.neural_networks.layout import render
        return render(), sidebar
    elif path == "/dynamical-systems":
        from modules.dynamical_systems.layout import render
        return render(), sidebar
    elif path == "/bayesian":
        from modules.bayesian.layout import render
        return render(), sidebar
    elif path == "/reinforcement-learning":
        from modules.reinforcement_learning.layout import render
        return render(), sidebar
    else:
        return _home_page(), sidebar


# ---------------------------------------------------------------------------
# Theme toggle: Switch value → store
# ---------------------------------------------------------------------------
@app.callback(
    Output("theme-store", "data"),
    Input("theme-toggle", "value"),
    prevent_initial_call=True,
)
def _update_theme(is_light):
    return "light" if is_light else "dark"


# ---------------------------------------------------------------------------
# Mobile offcanvas: open/close + fill with sidebar content
# ---------------------------------------------------------------------------
@app.callback(
    Output("sidebar-offcanvas", "is_open"),
    Output("sidebar-offcanvas", "children"),
    Input("sidebar-open-btn", "n_clicks"),
    State("url", "pathname"),
    prevent_initial_call=True,
)
def _open_offcanvas(n_clicks, pathname):
    from components.sidebar import make_sidebar
    return True, make_sidebar(pathname or "/")


# ---------------------------------------------------------------------------
# Home page layout
# ---------------------------------------------------------------------------
def _home_page():
    from models.registry import by_family

    # Build the model browser section by family
    families = by_family()
    _ACCENT = ["#58a6ff", "#3fb950", "#d2a8ff", "#ffa657", "#f85149", "#79c0ff"]
    family_rows = []
    for fi, (fam_name, records) in enumerate(families.items()):
        accent = _ACCENT[fi % len(_ACCENT)]
        cards = []
        for rec in records:
            level_badge = {"intro": "success", "intermediate": "warning", "advanced": "danger"}
            cards.append(
                dbc.Col(
                    dbc.Card(
                        dbc.CardBody([
                            html.Div([
                                dbc.Badge(rec.level.capitalize(),
                                          color=level_badge.get(rec.level, "secondary"),
                                          className="me-1", style={"fontSize": "0.7rem"}),
                            ], className="mb-1"),
                            html.H6(rec.name, className="card-title fw-bold mb-1",
                                    style={"fontSize": "0.92rem", "color": "var(--text)"}),
                            html.P(rec.one_line, className="card-text",
                                   style={"fontSize": "0.8rem", "color": "var(--muted)"}),
                            dcc.Link(
                                dbc.Button("Open", size="sm", outline=True,
                                           style={"fontSize": "0.75rem",
                                                  "borderColor": accent, "color": accent}),
                                href=f"/model/{rec.id}",
                            ),
                        ]),
                        className="module-card h-100",
                        style={"borderColor": "var(--border)", "backgroundColor": "var(--surface)"},
                    ),
                    xs=12, sm=6, md=4, lg=3,
                    className="mb-3",
                )
            )
        family_rows.append(html.Div([
            html.H4(fam_name, style={"color": accent, "fontSize": "1rem",
                                     "fontWeight": "700", "marginBottom": "0.75rem"}),
            dbc.Row(cards, className="g-2"),
            html.Hr(style={"borderColor": "var(--border)", "marginTop": "1.25rem"}),
        ]))

    return html.Div([
        dbc.Row(dbc.Col([
            html.H1(config.APP_TITLE, className="fw-bold mb-1",
                    style={"color": "var(--text)"}),
            html.P(config.APP_SUBTITLE, className="lead mb-3",
                   style={"color": "var(--muted)"}),
            dbc.Alert([
                html.H6("How to use", className="alert-heading mb-1",
                        style={"fontWeight": "700"}),
                html.P(
                    "Pick a model below. Each page shows an interactive chart with sliders, "
                    "the equation revealed step by step, and check-yourself questions. "
                    "Switch to Advanced view for derivations and fitting advice.",
                    className="mb-0", style={"fontSize": "0.88rem"},
                ),
            ], color="secondary", className="mb-4"),
            html.Hr(style={"borderColor": "var(--border)"}),
        ], width=12)),
        html.Div(family_rows),
    ])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(port=config.PORT, debug=config.DEBUG)
