"""Reference card component.

`make_reference_card(refs)` renders a styled bibliography card with
clickable links to seminal papers.
"""

import dash_bootstrap_components as dbc
from dash import html


def make_reference_card(refs: list[dict]) -> dbc.Card:
    """Build a bibliography reference card.

    Parameters
    ----------
    refs : list of dict with keys:
        - authors : str
        - year    : int
        - title   : str
        - journal : str
        - url     : str (optional)

    Returns
    -------
    dbc.Card
    """
    items = []
    for r in refs:
        url = r.get("url", "")
        title_el = (
            html.A(r["title"], href=url, target="_blank")
            if url
            else html.Span(r["title"])
        )
        items.append(
            html.Div(
                [
                    title_el,
                    html.Br(),
                    html.Span(
                        f"{r['authors']} ({r['year']}) — {r['journal']}",
                        style={"color": "#8b949e", "fontSize": "0.8rem"},
                    ),
                ],
                className="ref-entry",
            )
        )

    return dbc.Card(
        dbc.CardBody(
            [html.P("📚 Key References", className="section-label")] + items
        ),
        className="mt-3",
    )
