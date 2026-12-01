"""Reusable presentational components (HTML snippets styled by core/theme.py)."""
from __future__ import annotations

from datetime import datetime
from html import escape
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..core.config import BLUES, PALETTE as P, TIER_COLORS

_BADGE = {"info": "i", "warn": "!", "ok": "✓", "err": "×"}
PLOTLY_CONFIG = {"displaylogo": False, "displayModeBar": False}


# ----------------------------------------------------------------- header & sections
def _greeting() -> str:
    h = datetime.now().hour
    part = "morning" if h < 12 else "afternoon" if h < 18 else "evening"
    return f"Good {part} · {datetime.now():%A, %d %B %Y}"


def page_header(title: str, subtitle: str, eyebrow: str | None = None, chip: str | None = None) -> None:
    chips = f'<span class="bb-chip"><span class="bb-dot"></span>{escape(chip)}</span>' if chip else ""
    if eyebrow:
        chips += f'<span class="bb-chip dark">{escape(eyebrow)}</span>'
    st.markdown(
        f"""<div class="bb-header"><div>
        <div class="bb-eyebrow">{_greeting()}</div>
        <div class="bb-title">{escape(title)}</div>
        <div class="bb-sub">{escape(subtitle)}</div></div>
        <div class="bb-actions">{chips}</div></div>""",
        unsafe_allow_html=True)


def section(title: str, note: str | None = None, icon: str = "▦") -> None:
    small = f"<small>· {escape(note)}</small>" if note else ""
    st.markdown(f'<div class="bb-section"><span class="ico">{icon}</span>{escape(title)} {small}</div>',
                unsafe_allow_html=True)


def card(name: str):
    """White rounded panel (styled via its key class in theme.py). Use as a context manager."""
    return st.container(key=f"bbcard_{name}")


def card_title(title: str) -> None:
    st.markdown(f'<div class="bb-card-title">{escape(title)}</div>', unsafe_allow_html=True)


def callout(text: str, kind: str = "info") -> None:
    st.markdown(f'<div class="bb-callout {kind}"><span class="badge">{_BADGE.get(kind, "i")}</span>'
                f'<div>{text}</div></div>', unsafe_allow_html=True)


# ----------------------------------------------------------------- KPI cards
def sparkline(values: Sequence[float], width: int = 84, height: int = 58) -> str:
    """Mini bar 'equalizer' sparkline (SVG). The last bar is drawn full ink, the rest faded."""
    v = np.asarray([x for x in values if pd.notna(x)], dtype=float)
    if v.size == 0:
        return ""
    v = v[-10:]
    lo, hi = v.min(), v.max()
    norm = (v - lo) / (hi - lo) if hi > lo else np.full_like(v, 0.6)
    n, bw = len(v), 5
    gap = (width - n * bw) / max(n - 1, 1)
    bars = []
    for i, x in enumerate(norm):
        h = 8 + x * (height - 8)
        op = 1 if i == n - 1 else 0.25 + 0.6 * x
        bars.append(f'<rect x="{i * (bw + gap):.1f}" y="{height - h:.1f}" width="{bw}" height="{h:.1f}" '
                    f'rx="2.5" fill="{P["ink"]}" opacity="{op:.2f}"/>')
    return f'<svg class="bb-kpi-spark" width="{width}" height="{height}">{"".join(bars)}</svg>'


def delta_chip(text: str, trend: str = "up") -> str:
    """trend: 'up' (worse: higher risk), 'down' (better), 'flat'."""
    arrow = {"up": "▲", "down": "▼"}.get(trend, "•")
    return f'<span class="bb-delta {trend}"><b>{arrow}</b>{escape(text)}</span>'


def kpi(label: str, value: str, foot: str = "", delta: str | None = None, trend: str = "up",
        spark: Sequence[float] | None = None, help: str | None = None) -> str:
    info = f'<i title="{escape(help)}">i</i>' if help else "<i>i</i>"
    chip = delta_chip(delta, trend) if delta else ""
    return (f'<div class="bb-kpi"><div style="min-width:0">'
            f'<div class="bb-kpi-label">{escape(label)} {info}</div>'
            f'<div class="bb-kpi-value">{value}</div>'
            f'<div class="bb-kpi-foot">{foot} {chip}</div></div>'
            f'{sparkline(spark) if spark is not None else ""}</div>')


def kpi_row(cards: Iterable[str]) -> None:
    cards = list(cards)
    for col, html in zip(st.columns(len(cards)), cards):
        col.markdown(html, unsafe_allow_html=True)


def tier_badge(tier: str) -> str:
    c = TIER_COLORS.get(tier, P["muted"])
    return f'<span class="bb-badge" style="background:{c}1F;color:{c}">{escape(tier)} priority</span>'


def empty_state(title: str, body: str) -> None:
    st.markdown(f'<div class="bb-empty"><div style="font-size:1.6rem">📂</div>'
                f'<div style="font-weight:600;color:{P["text"]};margin:.3rem 0">{escape(title)}</div>'
                f'<div>{body}</div></div>', unsafe_allow_html=True)


# ----------------------------------------------------------------- charts & tables
def chart(fig: go.Figure, height: int | None = None, key: str | None = None) -> None:
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG, key=key, theme=None)


def table(df: pd.DataFrame, **kw) -> None:
    st.dataframe(df, hide_index=True, use_container_width=True, **kw)


def risk_gauge(risk: float, lo: float, hi: float, base: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=risk * 100,
        number=dict(suffix="%", font=dict(size=46, color=P["text"])),
        delta=dict(reference=base * 100, suffix=" pts vs national", relative=False,
                   increasing=dict(color=P["bad"]), decreasing=dict(color=P["good"]),
                   valueformat=".1f", font=dict(size=13)),
        gauge=dict(
            shape="angular",
            axis=dict(range=[0, 100], tickcolor=P["muted"], ticksuffix="%", tickfont=dict(color=P["muted"])),
            bar=dict(color=P["ink"], thickness=0.22),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[0, lo * 100], color=BLUES[4]),
                   dict(range=[lo * 100, hi * 100], color=BLUES[2]),
                   dict(range=[hi * 100, 100], color=BLUES[0])],
            threshold=dict(line=dict(color=P["warn"], width=3), value=base * 100, thickness=0.9),
        )))
    fig.update_layout(height=270, margin=dict(l=45, r=45, t=25, b=0))
    return fig


def auto_bar(df: pd.DataFrame, key: str) -> None:
    """Quick chart for a small result table: first text column on x, a chosen numeric column on y."""
    num = df.select_dtypes("number").columns.tolist()
    cat = [c for c in df.columns if c not in num]
    if not (cat and num) or len(df) > 40:
        return
    y = st.selectbox("Metric to chart", num, key=f"y_{key}")
    fig = go.Figure(go.Bar(x=df[cat[0]].astype(str), y=df[y], marker=dict(color=P["accent"], cornerradius=10),
                           marker_line_width=0, text=df[y].round(3), textposition="outside"))
    fig.update_layout(yaxis_title=y, xaxis_title=cat[0], height=340)
    chart(fig, key=f"c_{key}")
