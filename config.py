"""Application-level configuration constants."""

import os

PORT = int(os.environ.get("PORT", 8050))
# Debug tools are off unless COMPNEURO_DEBUG=1 (never enable on a public host).
DEBUG = os.environ.get("COMPNEURO_DEBUG") == "1"
APP_TITLE = "CompNeuro Study Tool"
APP_SUBTITLE = "An interactive curriculum for computational cognitive neuroscience"

# Dash Bootstrap Components theme
THEME = "FLATLY"

# MathJax CDN for LaTeX equation rendering
MATHJAX_CDN = (
    "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"
)
