"""A Word-style bullet-list input as a self-contained Streamlit component.

Renders a contenteditable bullet list: each line shows a • icon, pressing Enter
creates the next bullet, and the typed facts are returned to Python as a clean
list of strings. No third-party packages — just Streamlit's built-in component
bridge serving a static HTML/JS frontend.
"""

from __future__ import annotations

import os
from typing import List, Optional

import streamlit.components.v1 as components

# Directory containing index.html for the frontend.
_FRONTEND_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "components",
    "bullet_input",
)

_component_func = components.declare_component("bullet_input", path=_FRONTEND_DIR)


def bullet_input(
    placeholder: str = "",
    default: Optional[List[str]] = None,
    key: Optional[str] = None,
) -> List[str]:
    """Render the bullet-list editor and return the entered facts.

    Args:
        placeholder: Hint shown in the first empty bullet.
        default: Optional initial bullets to pre-fill.
        key: Streamlit widget key (needed to persist value across reruns).

    Returns:
        List of non-empty bullet strings, in order.
    """
    value = _component_func(
        placeholder=placeholder,
        default=default or [],
        key=key,
    )
    if not value:
        return []
    # Defensive: ensure clean strings even if the frontend sends stray entries.
    return [str(item).strip() for item in value if str(item).strip()]
