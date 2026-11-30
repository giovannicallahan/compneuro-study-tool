"""Progressive hint / solution reveal component.

`make_hint_panel(exercise_id, hints, solution)` renders a panel with
cumulative hint reveal (one hint at a time) and a final "Show Solution" reveal.
State is stored in a dcc.Store component per exercise.
"""

import dash_bootstrap_components as dbc
from dash import dcc, html


def make_hint_panel(
    exercise_id: str,
    hints: list[str],
    solution: str,
) -> html.Div:
    """Build a progressive hint + solution reveal panel.

    IDs exposed for callbacks:
        - f"{exercise_id}-hint-idx"   : dcc.Store (int, starts at 0)
        - f"{exercise_id}-hint-btn"   : Button n_clicks
        - f"{exercise_id}-solution-btn" : Button n_clicks
        - f"{exercise_id}-hint-area"  : Div children (rendered hints)
        - f"{exercise_id}-solution-area" : Div children (solution)
    """
    return html.Div(
        [
            # State stores
            dcc.Store(id=f"{exercise_id}-hint-idx", data=0),
            dcc.Store(id=f"{exercise_id}-solution-visible", data=False),

            # Buttons row
            dbc.Row(
                [
                    dbc.Col(
                        dbc.Button(
                            f"💡 Get a Hint (0 / {len(hints)})",
                            id=f"{exercise_id}-hint-btn",
                            color="warning",
                            outline=True,
                            size="sm",
                            n_clicks=0,
                        ),
                        width="auto",
                    ),
                    dbc.Col(
                        dbc.Button(
                            "👁 Show Solution",
                            id=f"{exercise_id}-solution-btn",
                            color="success",
                            outline=True,
                            size="sm",
                            n_clicks=0,
                        ),
                        width="auto",
                    ),
                ],
                className="mb-2 g-2",
            ),

            # Hints area
            html.Div(id=f"{exercise_id}-hint-area", children=[]),

            # Solution area
            html.Div(id=f"{exercise_id}-solution-area", children=[]),
        ],
        className="exercise-panel mt-3",
    )


def render_hints(hints: list[str], n_shown: int) -> list:
    """Return Dash children for the first *n_shown* hints."""
    if n_shown == 0:
        return []
    children = []
    for i in range(min(n_shown, len(hints))):
        children.append(
            html.Div(
                [
                    html.Strong(f"Hint {i + 1}: ", style={"fontSize": "0.85rem"}),
                    html.Span(hints[i], style={"fontSize": "0.85rem"}),
                ],
                className="hint-card",
            )
        )
    return children


def render_solution(solution: str, visible: bool) -> list:
    """Return Dash children for the solution block."""
    if not visible:
        return []
    return [
        html.Div(
            [
                html.Strong("✅ Solution:", className="d-block mb-1"),
                dcc.Markdown(
                    solution,
                    className="mb-0",
                    style={"fontSize": "0.85rem"},
                ),
            ],
            className="solution-card",
        )
    ]
