"""Reusable parameter panel component.

`make_parameter_panel(params)` returns a dbc.Card containing labeled sliders
and numeric inputs for each parameter spec.  The slider and number-input are
linked by the caller's callbacks (IDs follow the convention defined here).
"""

import dash_bootstrap_components as dbc
from dash import dcc, html


def make_parameter_panel(params: list[dict]) -> dbc.Card:
    """Build a parameter control card.

    Parameters
    ----------
    params : list of dict, each with keys:
        - id      : str   — base ID; slider gets "{id}-slider", input gets "{id}-input"
        - label   : str   — human-readable label
        - min     : float
        - max     : float
        - step    : float
        - value   : float — default value
        - unit    : str   — displayed after the numeric input (optional, default "")
        - marks   : dict  — optional slider marks

    Returns
    -------
    dbc.Card
    """
    rows = []
    for p in params:
        unit = p.get("unit", "")
        marks = p.get("marks", None)
        rows.append(
            dbc.Row(
                [
                    dbc.Col(
                        html.Label(
                            p["label"],
                            htmlFor=f"{p['id']}-slider",
                            className="fw-semibold mb-0",
                            style={"fontSize": "0.85rem"},
                        ),
                        width=12,
                    ),
                    dbc.Col(
                        dcc.Slider(
                            id=f"{p['id']}-slider",
                            min=p["min"],
                            max=p["max"],
                            step=p["step"],
                            value=p["value"],
                            marks=marks,
                            tooltip={"placement": "bottom", "always_visible": False},
                            className="mb-0",
                        ),
                        width=8,
                    ),
                    dbc.Col(
                        dbc.InputGroup(
                            [
                                dbc.Input(
                                    id=f"{p['id']}-input",
                                    type="number",
                                    value=p["value"],
                                    min=p["min"],
                                    max=p["max"],
                                    step=p["step"],
                                    size="sm",
                                    debounce=True,
                                ),
                                dbc.InputGroupText(unit, style={"fontSize": "0.75rem"}),
                            ],
                            size="sm",
                        ),
                        width=4,
                    ),
                ],
                className="mb-2 align-items-center",
            )
        )

    return dbc.Card(
        dbc.CardBody(
            [html.P("Parameters", className="section-label")] + rows,
        ),
        className="mb-3",
    )
