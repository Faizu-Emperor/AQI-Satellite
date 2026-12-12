"""CPCB category HTML badges for Streamlit."""

from __future__ import annotations

import html

from aqi.aqi_utils import category_color


def category_badge_html(category: str) -> str:
    color = category_color(category)
    safe = html.escape(category)
    return (
        f'<span style="background:{color};color:#111;padding:6px 14px;border-radius:8px;'
        f'font-weight:600;font-size:1.05rem;display:inline-block;">{safe}</span>'
    )