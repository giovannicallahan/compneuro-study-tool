"""CompNeuro Study Tool — Dash application entry point."""

import os

import dash
import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, ctx, dcc, html, no_update

import config
import security

# ---------------------------------------------------------------------------
# App initialisation
# ---------------------------------------------------------------------------
app = dash.Dash(
    __name__,
    external_stylesheets=[
        getattr(dbc.themes, config.THEME),
        "https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap",
    ],
    external_scripts=[config.MATHJAX_CDN],
    suppress_callback_exceptions=True,
    title=config.APP_TITLE,
)
server = app.server  # expose WSGI server for gunicorn if needed

# Security headers on every response. The policy lists the only outside hosts the
# page uses: jsDelivr (Bootstrap theme, MathJax) and Google Fonts. Dash needs
# inline scripts and Plotly needs eval, so both stay allowed for scripts.
_CSP = "; ".join([
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.jsdelivr.net",
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com",
    "font-src 'self' data: https://cdn.jsdelivr.net https://fonts.gstatic.com",
    "img-src 'self' data: blob:",
    "connect-src 'self'",
    "worker-src 'self' blob:",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'self'",
])
SECURITY_HEADERS = {
    "Content-Security-Policy": _CSP,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "SAMEORIGIN",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
}


# Request size cap and per-visitor rate limit (see security.py).
security.init(server)


@server.after_request
def _add_security_headers(response):
    for name, value in SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    return response

# ---------------------------------------------------------------------------
# Top-level layout
# ---------------------------------------------------------------------------
app.layout = dbc.Container(
    fluid=True,
    style={"backgroundColor": "var(--bg)", "minHeight": "100vh", "padding": 0},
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

    path = pathname[:200] if isinstance(pathname, str) and pathname else "/"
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
_START_HERE_IDS = ["sdt_2afc", "hyperbolic_discount", "rescorla_wagner_sim"]


def _model_row(rec):
    """One compact, fully clickable row for a model."""
    return dcc.Link(
        [
            html.Span(rec.level.capitalize(), className=f"level-pill level-{rec.level}"),
            html.Span([
                html.Span(rec.name, className="model-row-name"),
                html.Span(rec.one_line, className="model-row-line"),
            ], className="model-row-text"),
            html.Span("\u203a", className="model-row-arrow", **{"aria-hidden": "true"}),
        ],
        href=f"/model/{rec.id}",
        className="model-row",
    )


def _home_page():
    from models.registry import all_records, by_family, get as _get

    all_recs = all_records()
    families = by_family()
    all_families = sorted(set(r.family for r in all_recs))
    all_levels = ["intro", "intermediate", "advanced"]

    start_here = [_model_row(r) for r in (_get(i) for i in _START_HERE_IDS) if r]

    # One collapsible group per family keeps the page short; search opens everything.
    family_groups = [
        html.Details([
            html.Summary([fam_name, html.Span(f"{len(records)} models", className="family-count")]),
            html.Div(html.Div([_model_row(r) for r in records], className="model-grid"),
                     className="family-body"),
        ], className="family", id=f"family-section-{fi}")
        for fi, (fam_name, records) in enumerate(families.items())
    ]

    return html.Div([
        html.Div([
            html.Div(f"{len(all_recs)} interactive models \u00b7 {len(families)} families",
                     className="home-eyebrow"),
            html.H1(config.APP_TITLE),
            html.P(config.APP_SUBTITLE + ". Every page has a live chart, the equation built up "
                   "one step at a time, and questions to check yourself.", className="home-sub"),
            html.Div([
                html.Label("Search models", htmlFor="home-search", className="visually-hidden"),
                html.Label("Filter by family", htmlFor="home-family-filter", className="visually-hidden"),
                html.Label("Filter by level", htmlFor="home-level-filter", className="visually-hidden"),
            ]),
            html.Div([
                dbc.Input(id="home-search", placeholder="Search models", type="search",
                          debounce=False, maxLength=80),
                dbc.Select(id="home-family-filter",
                           options=[{"label": "All families", "value": "all"}] +
                                   [{"label": f, "value": f} for f in all_families],
                           value="all"),
                dbc.Select(id="home-level-filter",
                           options=[{"label": "All levels", "value": "all"}] +
                                   [{"label": lv.capitalize(), "value": lv} for lv in all_levels],
                           value="all"),
            ], className="home-filters"),
        ], className="home-hero"),
        # Filtered results (shown when any filter is active)
        html.Div(id="home-filtered-results"),
        # Default view (hidden when any filter is active)
        html.Div([
            html.Div([
                html.H2("New here? Start with these", className="home-section-title"),
                html.Div(start_here, className="model-grid"),
            ]),
            html.Div([
                html.H2("Browse by family", className="home-section-title"),
                html.Div(family_groups),
            ]),
        ], id="home-family-rows", style={"display": "flex", "flexDirection": "column", "gap": "1.25rem"}),
    ], className="home")


_HOME_DEFAULT_STYLE = {"display": "flex", "flexDirection": "column", "gap": "1.25rem"}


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
    search = (search if isinstance(search, str) else "")[:80].strip().lower()
    # "all" is the no-filter choice; an empty value made the select render blank
    family_filter = "" if family_filter in (None, "all") else family_filter
    level_filter = "" if level_filter in (None, "all") else level_filter

    # No filter active: show the default view, hide filtered results
    if not search and not family_filter and not level_filter:
        return [], _HOME_DEFAULT_STYLE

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
        return [html.P("No models match. Try a shorter search or clear a filter.",
                       className="home-empty")], {"display": "none"}

    count = f"{len(recs)} model" + ("" if len(recs) == 1 else "s")
    return [html.H2(count, className="home-section-title"),
            html.Div([_model_row(r) for r in recs], className="model-grid")], {"display": "none"}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(port=config.PORT, debug=config.DEBUG)
