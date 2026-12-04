"""Design tokens: the one place colours, type and shape are defined.

styles.css reads these as CSS variables (theme.py writes them), and charts.py uses them
directly, so a chart and the page around it can't drift apart. .streamlit/config.toml repeats
the few colours Streamlit's own widgets need.
"""

COLOR = {
    # Surfaces
    "canvas": "#F4F1EA",
    "surface": "#F9F7F2",
    "sunken": "#ECE8DF",
    "rule": "#E0DACE",
    "rule-strong": "#CBC3B4",
    # Ink
    "ink": "#16201B",
    "ink-2": "#4E5751",
    "ink-3": "#80877F",
    "ink-4": "#AEB2AA",
    # Brand
    "forest": "#174A33",
    "forest-deep": "#0F3524",
    "positive": "#1F6B46",
    "negative": "#A24E3C",
    # Sidebar
    "night": "#0F1D18",
    "night-2": "#0A1511",
    "night-ink": "#E8EDE9",
    "night-ink-2": "#93A39A",
}

# Data colours, darkest first. Allocation slices take them in order; the forest leads.
SERIES = ("#174A33", "#5E8C72", "#9DBBA8", "#D3DFD5", "#B9A98C", "#7C6F5B")

# Realized lines are solid; expected values are dashed with a soft band.
REALIZED_LINE = {"color": COLOR["forest"], "width": 2}
EXPECTED_LINE = {"color": COLOR["forest"], "width": 1.6, "dash": "4px,4px"}
EXPECTED_BAND = "rgba(94, 140, 114, 0.14)"
BENCHMARK_LINE = {"color": "#BDBFB6", "width": 1.2}

FONT = {
    "sans": "Jost, 'Helvetica Neue', Arial, sans-serif",
    "serif": "Newsreader, Georgia, 'Times New Roman', serif",
}

RADIUS = {"sm": "8px", "md": "10px", "lg": "16px"}

EASE = "cubic-bezier(0.22, 0.61, 0.36, 1)"
