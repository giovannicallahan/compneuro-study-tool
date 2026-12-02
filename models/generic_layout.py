"""
models/generic_layout.py — One page template for every model.

render_model_page(model_id) -> html.Div

Page order (from DIRECTION.md):
  1. Name, one-line, level badge, prerequisites
  2. Plain question + everyday example  (no symbols)
  3. Interactive figure + sliders (with aria-label, caption, glossary links) + Reset + Presets
  4. Step-by-step equation reveal (step 1 = simplest piece, each step adds one term)
  5. Assumptions + when not to use
  6. Check yourself (3 Q&A, answers hidden)
  7. Go deeper  (collapsed; hidden in Beginner mode)
  8. References
"""

from __future__ import annotations

import re

import dash_bootstrap_components as dbc
from dash import dcc, html

from glossary import GLOSSARY
from models.registry import ModelRecord, get, default_params

_LEVEL_COLORS = {"intro": "success", "intermediate": "warning", "advanced": "danger"}
_C = ["#58a6ff", "#f85149", "#3fb950", "#ffa657", "#d2a8ff"]

# ---------------------------------------------------------------------------
# Glossary linking helpers
# ---------------------------------------------------------------------------

def _glossary_span(text: str) -> list:
    """Return a list of html elements with glossary terms wrapped in tooltips."""
    # Build a sorted list of terms (longest first to avoid partial matches)
    terms = sorted(GLOSSARY.keys(), key=len, reverse=True)
    # Simple approach: return plain text with dbc.Tooltip for each found term
    # We scan once and replace the first occurrence of each term
    lower = text.lower()
    matches = []
    for term in terms:
        idx = lower.find(term)
        if idx != -1:
            matches.append((idx, term))

    if not matches:
        return [text]

    # Sort by position
    matches.sort(key=lambda x: x[0])
    # Deduplicate overlapping
    deduped = []
    last_end = -1
    for idx, term in matches:
        if idx >= last_end:
            deduped.append((idx, term))
            last_end = idx + len(term)

    result = []
    cursor = 0
    for idx, term in deduped:
        if idx > cursor:
            result.append(text[cursor:idx])
        result.append(html.Abbr(
            text[idx:idx + len(term)],
            title=GLOSSARY[term],
            className="glossary-term",
            tabIndex=0,
            **{"aria-label": f"{text[idx:idx+len(term)]}: {GLOSSARY[term]}"},
        ))
        cursor = idx + len(term)
    if cursor < len(text):
        result.append(text[cursor:])
    return result


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def render_model_page(model_id: str) -> html.Div:
    record = get(model_id)
    if record is None:
        return html.Div([
            html.H3("Model not found", style={"color": "#f85149"}),
            html.P(f"No model registered with id '{model_id}'."),
            dcc.Link("Back to home", href="/"),
        ], className="py-4")

    return html.Div([
        _header(record),
        html.Hr(style={"borderColor": "var(--border)"}),
        _plain_intro(record),
        html.Hr(style={"borderColor": "var(--border)"}),
        _figure_section(record),
        html.Hr(style={"borderColor": "var(--border)"}),
        *_surface_section(record),
        # Everything below is folded: one tap opens a section, so the page stays short.
        html.Div([
            *_guide_section(record),
            _equation_section(record),
            _assumptions_section(record),
            _check_yourself_section(record),
            _go_deeper_section(record),
            _references_section(record),
        ], className="fold-stack"),
    ], id=f"model-page-{model_id}", className="model-page")


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------

def _fold(title: str, children, hint: str = "", **kwargs) -> html.Details:
    """A section that stays closed until its title is tapped."""
    summary = [html.Span(title, className="fold-title")]
    if hint:
        summary.append(html.Span(hint, className="fold-hint"))
    return html.Details(
        [html.Summary(summary), html.Div(children, className="fold-body")],
        className="fold", **kwargs,
    )


def _header(r: ModelRecord) -> html.Div:
    badge_color = _LEVEL_COLORS.get(r.level, "secondary")
    prereq_links = []
    for pid in r.prerequisites:
        prec = get(pid)
        label = prec.name if prec else pid
        prereq_links.append(dcc.Link(label, href=f"/model/{pid}",
                                     style={"color": "var(--accent)", "marginRight": "0.5rem",
                                            "fontSize": "0.85rem"}))
    return html.Div([
        html.Div([
            dbc.Badge(r.level.capitalize(), color=badge_color, className="me-2",
                      style={"fontSize": "0.75rem"}),
            dbc.Badge(r.family, color="secondary", style={"fontSize": "0.75rem"}),
        ], className="mb-2"),
        html.H1(r.name, className="model-title"),
        html.P(r.one_line, className="model-one-line"),
        html.Div(
            ([html.Span("Read first: ", style={"fontSize": "0.82rem", "color": "var(--muted)"})] +
             prereq_links) if prereq_links else [],
            className="mb-1",
        ),
        html.Div([
            html.Span("View: ", style={"fontSize": "0.82rem", "color": "var(--muted)",
                                       "marginRight": "0.4rem"}),
            dbc.RadioItems(
                id="model-level-toggle",
                options=[{"label": "Beginner", "value": "beginner"},
                         {"label": "Advanced", "value": "advanced"}],
                value="beginner",
                inline=True,
                className="d-inline-flex gap-3",
                style={"fontSize": "0.82rem"},
            ),
        ], className="mt-2"),
        html.Div(id=f"model-level-note-{r.id}", className="level-note",
                 **{"aria-live": "polite"}),
    ], className="mb-3")


def _surface_section(r: ModelRecord) -> list:
    from models.surface_view import surface_section
    return surface_section(r)


def _guide_section(r: ModelRecord) -> list:
    """In-depth 'How to use this model' guide. Returns [] when no guide exists."""
    g = r.guide or {}
    if not g:
        return []
    blocks = []
    for key, title in (("what_for", "What it is for"),
                       ("read_chart", "How to read the chart")):
        if g.get(key):
            blocks += [html.H6(title, className="guide-subhead"),
                       html.P(g[key], className="explanation-text")]
    if g.get("try_this"):
        blocks += [html.H6("Try this", className="guide-subhead"),
                   html.Ol([html.Li(step) for step in g["try_this"]],
                           className="explanation-text guide-steps")]
    for key, title in (("in_a_study", "Using it in a study"),
                       ("common_mistake", "A common mistake")):
        if g.get(key):
            blocks += [html.H6(title, className="guide-subhead"),
                       html.P(g[key], className="explanation-text")]
    return [_fold("How to use this model", html.Div(blocks, className="guide-section"),
                  hint="what it is for, things to try, a common mistake")]


def _plain_intro(r: ModelRecord) -> html.Div:
    return html.Div([
        html.H5("What question does this model answer?", className="section-label mt-0"),
        html.P(r.question_it_answers, className="explanation-text"),
        html.H5("Everyday example", className="section-label"),
        html.P(r.everyday_example, className="explanation-text"),
    ], className="mb-3")


def _figure_section(r: ModelRecord) -> html.Div:
    sliders = []
    for p in r.params:
        sid = f"model-slider-{r.id}-{p.name}"
        label_text = f"{p.label}" + (f" ({p.unit})" if p.unit else "")
        # Build plain_meaning with glossary links
        meaning_children = _glossary_span(p.plain_meaning)

        sliders.append(html.Div([
            html.Div([
                html.Label(
                    label_text,
                    htmlFor=sid,
                    style={"fontSize": "0.84rem", "color": "var(--text)",
                           "marginBottom": "0", "fontWeight": "500"},
                ),
                html.Span(
                    id=f"{sid}-display",
                    children=_fmt(p.default),
                    style={"fontSize": "0.82rem", "color": "var(--accent)",
                           "marginLeft": "0.5rem", "fontWeight": "600"},
                ),
            ], style={"display": "flex", "alignItems": "center",
                      "marginBottom": "0.1rem"}),
            html.Div(
                meaning_children,
                style={"fontSize": "0.75rem", "color": "var(--muted)",
                       "marginBottom": "0.3rem"},
            ),
            html.Div(
                dcc.Slider(
                    id=sid,
                    min=p.min, max=p.max, step=p.step, value=p.default,
                    marks=None,
                    tooltip={"placement": "bottom", "always_visible": False},
                    className="model-slider",
                ),
                role="group",
                **{"aria-label": label_text},
            ),
            html.Div(
                id=f"{sid}-caption",
                className="slider-caption",
            ),
        ], style={"marginBottom": "1rem"}))

    # Preset buttons — use index-based ids to avoid invalid characters in labels
    preset_btns = []
    for n, preset in enumerate(r.presets):
        preset_id = f"model-preset-{r.id}-{n}"
        preset_btns.append(
            dbc.Button(
                preset["label"],
                id=preset_id,
                size="sm",
                color="secondary",
                outline=True,
                className="me-1 mb-1 preset-btn",
            )
        )

    controls = html.Div([
        html.Div(sliders, className="param-panel"),
        html.Div([
            dbc.Button("Reset", id=f"model-reset-{r.id}", size="sm",
                       color="secondary", outline=True,
                       className="me-1 mb-1 preset-btn"),
            *preset_btns,
        ], className="mt-1"),
    ])

    return html.Div([
        html.H5("Interactive model", className="section-label mt-0"),
        dbc.Row([
            dbc.Col(controls, md=4, className="fig-controls"),
            dbc.Col([
                dcc.Graph(
                    id=f"model-fig-{r.id}",
                    config={"displayModeBar": False},
                    # The box sets the height (340 px here, 250 px on phones in
                    # style.css); the figure has no height of its own.
                    responsive=True,
                    style={"height": "340px"},
                ),
                html.P(
                    id=f"model-fig-caption-{r.id}",
                    style={"fontSize": "0.8rem", "color": "var(--muted)",
                           "marginTop": "0.3rem"},
                    **{"aria-live": "polite"},
                ),
            ], md=8, className="fig-chart"),
        ]),
    ], className="mb-3")


def _equation_section(r: ModelRecord) -> html.Div:
    if not r.equation_steps:
        return html.Div()

    # Steps are already ordered simplest-first in the registry data.
    # Render each as a card; step 1 appears first (index 0).
    steps = []
    for i, step in enumerate(r.equation_steps):
        steps.append(
            dbc.Card(
                dbc.CardBody([
                    html.Div(
                        f"Step {i + 1}",
                        style={"fontSize": "0.68rem", "fontWeight": "700",
                               "textTransform": "uppercase", "letterSpacing": "0.08em",
                               "color": "var(--muted)", "marginBottom": "0.25rem"},
                    ),
                    dcc.Markdown(
                        f"$$\n{step.latex}\n$$",
                        mathjax=True,
                        style={"margin": "0.4rem 0", "overflowX": "auto"},
                    ),
                    html.P(
                        step.narration,
                        style={"fontSize": "0.85rem", "color": "var(--muted)",
                               "marginBottom": "0"},
                    ),
                ]),
                className="mb-2",
                style={"backgroundColor": "var(--surface2)",
                       "borderColor": "var(--border)"},
            )
        )

    return _fold("The equation, step by step", [
        html.P(
            "Each card adds one new piece. Step 1 is the simplest version.",
            style={"fontSize": "0.82rem", "color": "var(--muted)",
                   "marginBottom": "0.75rem"},
        ),
        html.Div(steps),
    ], hint=f"{len(steps)} steps")


def _assumptions_section(r: ModelRecord) -> html.Div:
    assume_items = [html.Li(a, style={"fontSize": "0.88rem", "color": "var(--text)"})
                    for a in r.assumptions]
    when_not_items = [html.Li(w, style={"fontSize": "0.88rem", "color": "var(--text)"})
                      for w in r.when_not_to_use]

    cols = []
    if assume_items:
        cols.append(dbc.Col([
            html.H6("Assumptions", className="guide-subhead mt-0"),
            html.Ul(assume_items, style={"paddingLeft": "1.2rem"}),
        ], md=6))
    if when_not_items:
        cols.append(dbc.Col([
            html.H6("When not to use it", className="guide-subhead mt-0"),
            html.Ul(when_not_items, style={"paddingLeft": "1.2rem"}),
        ], md=6))

    return _fold("Assumptions and limits", dbc.Row(cols)) if cols else html.Div()


def _check_yourself_section(r: ModelRecord) -> html.Div:
    if not r.check_yourself:
        return html.Div()

    items = []
    for i, qa in enumerate(r.check_yourself):
        answer_id = f"model-qa-{r.id}-{i}-answer"
        btn_id = f"model-qa-{r.id}-{i}-btn"
        items.append(html.Div([
            html.P(f"{i + 1}. {qa['q']}",
                   style={"fontWeight": "600", "fontSize": "0.9rem",
                          "color": "var(--text)"}),
            dbc.Button("Show answer", id=btn_id, size="sm", color="secondary",
                       outline=True, className="mb-2",
                       style={"fontSize": "0.78rem"}),
            html.Div(
                dcc.Markdown(qa["a"],
                             style={"fontSize": "0.85rem", "color": "var(--muted)"}),
                id=answer_id,
                style={"display": "none"},
            ),
        ], className="mb-3"))

    return _fold("Check yourself", html.Div(items),
                 hint=f"{len(items)} questions", id=f"model-check-{r.id}")


def _go_deeper_section(r: ModelRecord) -> html.Div:
    if not r.expert:
        return html.Div()

    return _fold(
        "Go deeper",
        dcc.Markdown(r.expert, mathjax=True, className="explanation-text"),
        hint="derivation, fitting, variants", id=f"model-deeper-{r.id}",
    )


def _references_section(r: ModelRecord) -> html.Div:
    if not r.references:
        return html.Div()

    items = []
    for ref in r.references:
        url = ref.get("url", "")
        title = ref.get("title", "")
        title_el = html.A(title, href=url, target="_blank") if url else html.Span(title)
        items.append(html.Div([
            html.Span(f"{ref.get('authors', '')} ({ref.get('year', '')}). ",
                      style={"fontWeight": "600"}),
            title_el,
            html.Span(f". {ref.get('journal', '')}." if ref.get("journal") else ""),
        ], className="ref-entry"))

    return _fold("References", html.Div(items), hint=str(len(items)))


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _fmt(v: float) -> str:
    """Format a parameter value for display."""
    if v == int(v) and abs(v) < 1e6:
        return str(int(v))
    return f"{v:g}"
