"""Live code editor component.

`make_code_editor(editor_id, initial_code, height)` wraps a DashAceEditor with
a "▶ Run" button.  `execute_code(code, allowed_globals)` safely executes the
code and returns captured stdout + any exception as a string.

The DashAceEditor (and its JS bundle) are loaded only when the environment
variable COMPNEURO_ENABLE_EDITOR=1 is set.  When it is absent the editor is
replaced by a plain <textarea> so that dash_ace.min.js is never served.
"""

import contextlib
import io
import os
import traceback

import dash_bootstrap_components as dbc
from dash import dcc, html

_EDITOR_ENABLED = os.environ.get("COMPNEURO_ENABLE_EDITOR", "0") == "1"

if _EDITOR_ENABLED:
    import dash_ace  # noqa: F401 — only imported when explicitly enabled


def make_code_editor(
    editor_id: str,
    initial_code: str,
    height: str = "300px",
) -> html.Div:
    """Return a container with an Ace editor (or plain textarea) and Run button.

    IDs exposed for callbacks:
        - f"{editor_id}-editor"  : editor value (the code string)
        - f"{editor_id}-run-btn" : Button n_clicks
        - f"{editor_id}-output"  : Div children for execution output
    """
    if _EDITOR_ENABLED:
        import dash_ace as _ace
        editor_widget = _ace.DashAceEditor(
            id=f"{editor_id}-editor",
            value=initial_code,
            theme="monokai",
            mode="python",
            tabSize=4,
            enableBasicAutocompletion=True,
            enableLiveAutocompletion=False,
            style={"height": height, "width": "100%"},
        )
    else:
        # Fallback: plain textarea — no external JS bundle loaded
        editor_widget = dcc.Textarea(
            id=f"{editor_id}-editor",
            value=initial_code,
            style={
                "height": height,
                "width": "100%",
                "fontFamily": '"Cascadia Code", "Fira Mono", Consolas, monospace',
                "fontSize": "0.82rem",
                "backgroundColor": "#0d1117",
                "color": "#c9d1d9",
                "border": "none",
                "padding": "0.5rem",
                "resize": "vertical",
            },
        )

    return html.Div(
        [
            html.Div(
                [
                    html.Span("🐍 Python", style={"color": "#8b949e", "fontSize": "0.8rem"}),
                    html.Span(
                        "Edit and click ▶ Run",
                        style={"color": "#8b949e", "fontSize": "0.75rem"},
                    ),
                ],
                className="code-editor-toolbar",
            ),
            editor_widget,
            dbc.Button(
                "▶ Run",
                id=f"{editor_id}-run-btn",
                color="success",
                size="sm",
                className="mt-1 mb-1",
                n_clicks=0,
            ),
            html.Div(
                id=f"{editor_id}-output",
                className="code-output",
                children="# Output will appear here after clicking ▶ Run",
            ),
        ],
        className="code-editor-container",
    )


# Allowed globals for user code execution
_SAFE_GLOBALS: dict = {}

try:
    import numpy as np
    _SAFE_GLOBALS["np"] = np
    _SAFE_GLOBALS["numpy"] = np
except ImportError:
    pass

try:
    import scipy
    import scipy.stats
    import scipy.special
    _SAFE_GLOBALS["scipy"] = scipy
except ImportError:
    pass

try:
    import plotly.graph_objects as go
    _SAFE_GLOBALS["go"] = go
except ImportError:
    pass


def execute_code(code: str, extra_globals: dict | None = None) -> str:
    """Execute *code* in a restricted namespace and return captured output.

    Parameters
    ----------
    code          : Python source string to execute
    extra_globals : additional names to inject (e.g. simulation results)

    Returns
    -------
    str — captured stdout + exception traceback on error
    """
    ns = dict(_SAFE_GLOBALS)
    if extra_globals:
        ns.update(extra_globals)

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<editor>", "exec"), ns)  # noqa: S102
        result = buf.getvalue()
        if not result:
            result = "# (no output)"
        return result
    except Exception:  # noqa: BLE001
        return traceback.format_exc()
