"""How numbers are written on screen. Missing values show as an em dash, never as zero."""

DASH = "—"
MINUS = "−"  # a true minus sign, the same width as the plus


def money(x: float | None, cents: bool = False) -> str:
    """Takes dollars; returns e.g. "$86,420"."""
    if x is None:
        return DASH
    text = f"${abs(x):,.2f}" if cents else f"${abs(x):,.0f}"
    return f"{MINUS}{text}" if x < 0 else text


def compact_money(x: float | None) -> str:
    """Takes dollars; returns e.g. "$197.8K" or "$1.2M", for axes and tight spaces."""
    if x is None:
        return DASH
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= size:
            return f"${x / size:,.1f}{suffix}"
    return money(x)


def pct(x: float | None, digits: int = 1, signed: bool = False) -> str:
    """Takes a fraction (0.126); returns "12.6%", or "+12.6%" when signed."""
    if x is None:
        return DASH
    text = f"{abs(x) * 100:,.{digits}f}%"
    if x < 0:
        return f"{MINUS}{text}"
    return f"+{text}" if signed and x > 0 else text


def ratio(x: float | None, digits: int = 2) -> str:
    """Takes a ratio such as a Sharpe ratio; returns e.g. "0.84"."""
    if x is None:
        return DASH
    return f"{MINUS}{abs(x):.{digits}f}" if x < 0 else f"{x:.{digits}f}"


def label(key: str) -> str:
    """Takes a model key such as "us_equity"; returns "US equity"."""
    text = key.replace("_", " ").capitalize()
    return text.replace("Us ", "US ")
