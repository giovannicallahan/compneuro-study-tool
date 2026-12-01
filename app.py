"""CompNeuro Study Tool — Dash application entry point."""

import os

import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, ctx, dcc, html, no_update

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
        dcc.Store(id="level-store", storage_type="local", data="beginner"),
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
                # Sidebar column — hidden below md breakpoint
                dbc.Col(
                    id="sidebar-col",
                    children=[],
                    md=2,
                    className="p-0 d-none d-md-block",
                    style={"minHeight": "100vh"},
                ),
                # Main content column — full-width on xs/sm, 10/12 on md+
                dbc.Col(
                    id="page-content",
                    children=[],
                    xs=12,
                    md=10,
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
    State("theme-store", "data"),
)
def render_page(pathname, theme):
    from components.sidebar import make_sidebar

    path = pathname or "/"
    sidebar = make_sidebar(path, is_light=(theme == "light"))  # desktop copy

    # Generic model page  /model/<id>
    if path.startswith("/model/"):
        model_id = path[len("/model/"):]
        from models.generic_layout import render_model_page
        return render_model_page(model_id), sidebar

    return _home_page(), sidebar


# ---------------------------------------------------------------------------
# Theme toggle: Switch value → store (desktop and mobile copies)
# ---------------------------------------------------------------------------
@app.callback(
    Output("theme-store", "data"),
    Input({"type": "theme-toggle", "loc": ALL}, "value"),
    prevent_initial_call=True,
)
def _update_theme(_values):
    # Either copy of the switch (desktop column or mobile drawer) may fire.
    # Each copy is rendered with the stored theme, so there is no callback
    # writing back to the switches (that would be a dependency cycle).
    if not ctx.triggered or ctx.triggered_id is None:
        return no_update
    return "light" if ctx.triggered[0]["value"] else "dark"


# ---------------------------------------------------------------------------
# Mobile offcanvas: open on button click, close on navigation
# ---------------------------------------------------------------------------
@app.callback(
    Output("sidebar-offcanvas", "is_open"),
    Output("sidebar-offcanvas", "children"),
    Input("sidebar-open-btn", "n_clicks"),
    Input("url", "pathname"),
    State("theme-store", "data"),
    prevent_initial_call=True,
)
def _open_offcanvas(n_clicks, pathname, theme):
    from components.sidebar import make_sidebar
    # Close the drawer on any URL change (navigation); open only on button click
    if ctx.triggered_id == "url":
        return False, no_update
    return True, make_sidebar(pathname or "/", id_suffix="-mobile", is_light=(theme == "light"))



# ---------------------------------------------------------------------------
# Level store: persist Beginner/Advanced across page navigations
# ---------------------------------------------------------------------------
@app.callback(
    Output("level-store", "data"),
    Input("model-level-toggle", "value"),
    prevent_initial_call=True,
)
def _save_level(value):
    return value or "beginner"


@app.callback(
    Output("model-level-toggle", "value"),
    Input("url", "pathname"),
    State("level-store", "data"),
    prevent_initial_call=False,
)
def _restore_level(_pathname, stored):
    return stored or "beginner"



# ---------------------------------------------------------------------------
# Home page layout
# ---------------------------------------------------------------------------
_LEVEL_BADGE = {"intro": "success", "intermediate": "warning", "advanced": "danger"}
_ACCENT = ["#58a6ff", "#3fb950", "#d2a8ff", "#ffa657", "#f85149", "#79c0ff"]


def _make_model_card(rec, accent):
    return dbc.Col(
        dbc.Card(
            dbc.CardBody([
                html.Div([
                    dbc.Badge(rec.level.capitalize(),
                              color=_LEVEL_BADGE.get(rec.level, "secondary"),
                              className="me-1", style={"fontSize": "0.7rem"}),
                    dbc.Badge(rec.family, color="secondary",
                              className="me-1", style={"fontSize": "0.7rem", "opacity": "0.7"}),
                ], className="mb-1"),
                html.H6(rec.name, className="card-title fw-bold mb-1",
                        style={"fontSize": "0.92rem", "color": "var(--text)"}),
                html.P(rec.one_line, className="card-text",
                       style={"fontSize": "0.8rem", "color": "var(--muted)"}),
                dbc.Button("Open", size="sm", outline=True,
                           href=f"/model/{rec.id}",
                           className="open-btn"),
            ]),
            className="module-card h-100",
            style={"borderColor": "var(--border)", "backgroundColor": "var(--surface)"},
        ),
        xs=12, sm=6, md=4, lg=3,
        className="mb-3",
    )


def _home_page():
    from models.registry import all_records, by_family

    all_recs = all_records()
    families = by_family()
    all_families = sorted(set(r.family for r in all_recs))
    all_levels = ["intro", "intermediate", "advanced"]

    # --- Start here: 3 beginner models ---
    start_here_ids = ["sdt_2afc", "hyperbolic_discount", "rescorla_wagner_sim"]
    start_here_cards = []
    for sid in start_here_ids:
        from models.registry import get as _get
        rec = _get(sid)
        if rec:
            start_here_cards.append(_make_model_card(rec, _ACCENT[0]))

    # --- Family-grouped cards (for the filtered view) ---
    family_rows = []
    for fi, (fam_name, records) in enumerate(families.items()):
        accent = _ACCENT[fi % len(_ACCENT)]
        cards = [_make_model_card(rec, accent) for rec in records]
        family_rows.append(html.Div([
            html.H4(fam_name, style={"color": accent, "fontSize": "1rem",
                                     "fontWeight": "700", "marginBottom": "0.75rem"}),
            dbc.Row(cards, className="g-2"),
            html.Hr(style={"borderColor": "var(--border)", "marginTop": "1.25rem"}),
        ], id=f"family-section-{fi}"))

    return html.Div([
        dbc.Row(dbc.Col([
            html.H1(config.APP_TITLE, className="fw-bold mb-1",
                    style={"color": "var(--text)"}),
            html.P(config.APP_SUBTITLE, className="lead mb-3",
                   style={"color": "var(--muted)"}),
            # --- Start here path ---
            dbc.Card(dbc.CardBody([
                html.H5("New here? Start with these", className="fw-bold mb-2",
                        style={"color": "var(--text)"}),
                html.P(
                    "Each page has an interactive chart, the equation revealed step by step, "
                    "and check-yourself questions. No maths background needed for the intro models.",
                    className="mb-3", style={"fontSize": "0.88rem", "color": "var(--muted)"},
                ),
                dbc.Row(start_here_cards, className="g-2"),
            ]), className="mb-4",
               style={"borderColor": "var(--border)", "backgroundColor": "var(--surface)"}),
            # --- Search and filters ---
            dbc.Row([
                dbc.Col(dbc.Input(id="home-search", placeholder="Search models…",
                                  type="text", debounce=False,
                                  style={"fontSize": "0.88rem"}), xs=12, md=5, className="mb-2"),
                dbc.Col(dbc.Select(id="home-family-filter",
                                   options=[{"label": "All families", "value": ""}] +
                                           [{"label": f, "value": f} for f in all_families],
                                   value="",
                                   style={"fontSize": "0.88rem"}), xs=12, md=3, className="mb-2"),
                dbc.Col(dbc.Select(id="home-level-filter",
                                   options=[{"label": "All levels", "value": ""}] +
                                           [{"label": lv.capitalize(), "value": lv} for lv in all_levels],
                                   value="",
                                   style={"fontSize": "0.88rem"}), xs=12, md=3, className="mb-2"),
            ], className="mb-3 g-2 align-items-center"),
            html.Hr(style={"borderColor": "var(--border)"}),
        ], width=12)),
        # Filtered results container (shown when any filter is active)
        html.Div(id="home-filtered-results"),
        # Default family view (hidden when any filter is active)
        html.Div(family_rows, id="home-family-rows", style={"display": "block"}),
    ])


@app.callback(
    Output("home-filtered-results", "children"),
    Output("home-family-rows", "style"),
    Input("home-search", "value"),
    Input("home-family-filter", "value"),
    Input("home-level-filter", "value"),
    prevent_initial_call=False,
)
def _filter_home(search, family_filter, level_filter):
    from models.registry import all_records
    search = (search or "").strip().lower()
    family_filter = family_filter or ""
    level_filter = level_filter or ""

    # No filter active → show family rows, hide filtered results
    if not search and not family_filter and not level_filter:
        return [], {"display": "block"}

    recs = all_records()
    if family_filter:
        recs = [r for r in recs if r.family == family_filter]
    if level_filter:
        recs = [r for r in recs if r.level == level_filter]
    if search:
        recs = [r for r in recs if
                search in r.name.lower() or search in r.one_line.lower() or
                search in r.family.lower()]

    if not recs:
        return [html.P("No models match the current filter.",
                       style={"color": "var(--muted)", "fontStyle": "italic"})], {"display": "none"}

    cards = [_make_model_card(r, _ACCENT[0]) for r in recs]
    return [dbc.Row(cards, className="g-2")], {"display": "none"}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(port=config.PORT, debug=config.DEBUG)
