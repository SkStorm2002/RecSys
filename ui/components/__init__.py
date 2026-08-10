"""Reusable UI fragments.

Each module splits into a pure `*_html()` builder and a thin render wrapper that
calls Streamlit. The split is deliberate: the builders carry all the logic —
escaping, truncation, ordering, chip selection — and are unit-testable without a
browser or an app context, which is why the UI has real tests rather than a
screenshot and hope.
"""

from ui.components import cards, chips, lanes, panels

__all__ = ["cards", "chips", "lanes", "panels"]
