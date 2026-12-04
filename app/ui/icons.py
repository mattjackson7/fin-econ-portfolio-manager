"""Line icons drawn on a 24px grid with a 1.5px stroke, so they read as one set.

Streamlit's HTML sanitizer removes inline <svg>, so icons are drawn as CSS masks: mask(name)
returns a url() for mask-image, and the element's background colour becomes the icon colour.
"""
from urllib.parse import quote

PATHS = {
    "home": '<path d="M4 10.4 12 4l8 6.4V20h-5.5v-5.5h-5V20H4z"/>',
    "portfolio": '<rect x="4" y="12.5" width="3.5" height="7.5" rx=".6"/>'
                 '<rect x="10.25" y="8" width="3.5" height="12" rx=".6"/>'
                 '<rect x="16.5" y="4" width="3.5" height="16" rx=".6"/>',
    "optimize": '<path d="M4 4v16h16"/><path d="M7.5 17Q9.5 8.5 19.5 6.5"/>'
                '<circle cx="11.6" cy="10.1" r="1.7" fill="currentColor" stroke="none"/>',
    "research": '<path d="M12 3.5 20.5 8 12 12.5 3.5 8z"/><path d="m3.5 12 8.5 4.5 8.5-4.5"/>'
                '<path d="m3.5 16 8.5 4.5 8.5-4.5"/>',
    "trade": '<path d="M4 8h15M15.5 4.5 19 8l-3.5 3.5"/><path d="M20 16H5M8.5 12.5 5 16l3.5 3.5"/>',
    "goals": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="4"/>'
             '<circle cx="12" cy="12" r="1" fill="currentColor" stroke="none"/>',
    "settings": '<path d="M4 7h9.5M18.5 7H20M4 17h3.5M12.5 17H20"/>'
                '<circle cx="16" cy="7" r="2.3"/><circle cx="10" cy="17" r="2.3"/>',
    "assistant": '<path d="M4.5 6.5a2 2 0 0 1 2-2h11a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H10l-4.5 3.5v-3.5h0a2 2 0 0 1-1-1.7z"/>'
                 '<path d="M8.5 9.5h7M8.5 12.5h4.5"/>',
    "scenarios": '<path d="M3.5 12h3l2.5-6 4 12 2.5-6h5"/>',
    "external": '<path d="M13.5 4.5h6v6M19.5 4.5 11 13"/><path d="M17 14v4.5a1 1 0 0 1-1 1H5.5a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1H10"/>',
    "arrow": '<path d="M4.5 12h14.5M14 6.5l5.5 5.5-5.5 5.5"/>',
}

# The Stratos mark: two peaks, drawn as one line.
LOGO = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 34 22" fill="none" stroke="#000" '
        'stroke-width="1.2" stroke-linejoin="round" stroke-linecap="round">'
        '<path d="M1.5 20.5 12.5 4l7 10.5 4.5-6 8.5 12.5"/><path d="M8.5 10 12.5 13l3.2-4.4"/></svg>')


def svg(name: str, size: int = 20, stroke: float = 1.5) -> str:
    """Takes an icon name; returns inline SVG markup in the current text colour."""
    return (f'<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" '
            f'stroke="currentColor" stroke-width="{stroke}" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true">{PATHS[name]}</svg>')


def mask(name: str) -> str:
    """Takes an icon name (or "logo"); returns a CSS url() of it, for mask-image."""
    if name == "logo":
        return f'url("data:image/svg+xml,{quote(LOGO)}")'
    markup = svg(name).replace("currentColor", "#000")
    markup = markup.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    return f'url("data:image/svg+xml,{quote(markup)}")'
