"""CompNeuro Study Tool — Dash application entry point."""

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, dcc, html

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
        dbc.Row(
            [
                # Sidebar column — rendered by callback so accordion stays correct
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
                    style={"backgroundColor": "#0f1117", "minHeight": "100vh"},
                ),
            ],
            className="g-0",
        ),
    ],
)

# ---------------------------------------------------------------------------
# Register module callbacks (must happen before app.run)
# ---------------------------------------------------------------------------
def _register_all_callbacks():
    from modules.neural_networks import callbacks as nn_cb
    from modules.dynamical_systems import callbacks as ds_cb
    from modules.bayesian import callbacks as bay_cb
    from modules.reinforcement_learning import callbacks as rl_cb

    nn_cb.register(app)
    ds_cb.register(app)
    bay_cb.register(app)
    rl_cb.register(app)


_register_all_callbacks()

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

    sidebar = make_sidebar(pathname or "/")

    if pathname == "/neural-networks":
        from modules.neural_networks.layout import render
        return render(), sidebar
    elif pathname == "/dynamical-systems":
        from modules.dynamical_systems.layout import render
        return render(), sidebar
    elif pathname == "/bayesian":
        from modules.bayesian.layout import render
        return render(), sidebar
    elif pathname == "/reinforcement-learning":
        from modules.reinforcement_learning.layout import render
        return render(), sidebar
    else:
        return _home_page(), sidebar


# ---------------------------------------------------------------------------
# Home page layout
# ---------------------------------------------------------------------------
def _home_page():
    cards = []
    icons = ["🧠", "⚡", "🎲", "🏆"]
    accent_colors = ["#58a6ff", "#3fb950", "#d2a8ff", "#ffa657"]

    for i, route in enumerate(config.ROUTES):
        name = config.ROUTES[route]
        desc = config.MODULE_DESCRIPTIONS[route]
        subtopics = config.MODULE_SUBTOPICS[route]
        cards.append(
            dbc.Col(
                dbc.Card(
                    dbc.CardBody([
                        html.H3(
                            f"{icons[i]} {name}",
                            className="card-title fw-bold",
                            style={"color": accent_colors[i]},
                        ),
                        html.P(desc, className="card-text"),
                        html.Ul(
                            [html.Li(st, style={"fontSize": "0.85rem", "color": "#8b949e"}) for st in subtopics],
                            className="mb-3",
                        ),
                        dcc.Link(
                            dbc.Button("Start →", size="sm",
                                       style={"backgroundColor": accent_colors[i],
                                              "border": "none", "color": "#0f1117",
                                              "fontWeight": "700"}),
                            href=route,
                        ),
                    ]),
                    className="module-card h-100",
                    style={"borderColor": "#30363d"},
                ),
                md=6,
                className="mb-4",
            )
        )

    return html.Div([
        dbc.Row(dbc.Col([
            html.H1(config.APP_TITLE, className="fw-bold mb-1",
                    style={"color": "#e6edf3"}),
            html.P(config.APP_SUBTITLE, className="lead mb-4",
                   style={"color": "#8b949e"}),
            html.Hr(style={"borderColor": "#30363d"}),
        ], width=12)),
        dbc.Row(dbc.Col(
            dbc.Alert([
                html.H5("📖 How to use this tool", className="alert-heading"),
                html.P(
                    "Each module contains interactive simulations with parameter sliders — "
                    "adjust any slider and the chart updates instantly. "
                    "The live code editor lets you write and run real Python "
                    "(NumPy + SciPy + Plotly are pre-imported). "
                    "Practice exercises offer progressive hints — click "
                    "\"💡 Get a Hint\" as many times as you need before "
                    "revealing the full solution.",
                    className="mb-0",
                ),
            ], color="secondary", className="mb-4"),
            width=12,
        )),
        dbc.Row(cards),
    ])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(port=config.PORT, debug=config.DEBUG)
