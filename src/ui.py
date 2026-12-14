"""
Shared design system
====================

One place for the visual language, so eight tabs in four dashboards look like
one product rather than four different apps.

Rules this file enforces
------------------------
* **No decorative statistics.** Every number rendered through ``kpi()`` or
  ``so_what()`` must carry an interpretation. A figure with no decision
  attached is clutter, and the brief was explicit about that.
* **Simulated things are labelled where they are shown,** not in a footnote at
  the bottom of a page nobody scrolls to. ``prototype_badge()`` sits next to the
  thing it qualifies.
* **One accent, one warning colour, one severity ramp.** Charts share
  ``PLOTLY_TEMPLATE`` so a legend in the Admin dashboard means the same thing
  as the same legend on the farmer's phone.
* **Hedges are structural.** ``ESTIMATE`` / ``PROJECTED`` prefixes live here so
  a claim about carbon or credit can never slip out unqualified.
"""
from __future__ import annotations

import streamlit as st
import plotly.graph_objects as go
import plotly.io as pio

# ---------------------------------------------------------------------------
INK = "#0F1B2D"
MUTED = "#5A6B82"
LINE = "#E3E8EF"
SURFACE = "#FFFFFF"
CANVAS = "#F6F8FB"

ACCENT = "#0B6E4F"        # deep green — water / the product's own colour
ACCENT_SOFT = "#E6F2EE"
BLUE = "#0B63CE"
AMBER = "#C77B0B"
RED = "#B3261E"

SEVERITY = {"low": "#2E7D32", "moderate": "#F59E0B", "high": "#B3261E",
            "severe": "#8E1B14"}

ESTIMATE = "est."
PROJECTED = "projected"

PLOTLY_TEMPLATE = dict(
    layout=go.Layout(
        font=dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif",
                  size=13, color=INK),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=28, b=8),
        hoverlabel=dict(bgcolor="white", bordercolor=LINE,
                        font=dict(size=12, color=INK)),
        xaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE,
                   tickfont=dict(color=MUTED, size=11)),
        yaxis=dict(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE,
                   tickfont=dict(color=MUTED, size=11)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1, font=dict(size=11)),
    ))

CROP_SERIES = ["#0B6E4F", "#C77B0B", "#0B63CE", "#7A4E9E", "#B3261E", "#4E7A8E"]


def install() -> None:
    """Register the template and the page chrome. Call once, at app start."""
    pio.templates["aquacast"] = PLOTLY_TEMPLATE
    pio.templates.default = "aquacast"


# ---------------------------------------------------------------------------
CSS = f"""
<style>
  html, body, [class*="css"] {{
      font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
  }}
  .block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1320px; }}
  h1, h2, h3, h4 {{ color: {INK}; letter-spacing: -0.015em;
      line-height: 1.35 !important; overflow-wrap: break-word; }}
  /* a badge sitting in a heading must never ride up over the words */
  .ac-badge {{ vertical-align: text-bottom; }}

  .ac-card {{
      background: {SURFACE}; border: 1px solid {LINE}; border-radius: 14px;
      padding: 18px 20px; margin-bottom: 14px;
  }}
  .ac-card.ac-flat {{ background: transparent; border: none; padding: 0; }}

  .ac-kpi .ac-label {{
      font-size: 11px; font-weight: 600; letter-spacing: .07em;
      text-transform: uppercase; color: {MUTED};
  }}
  .ac-kpi .ac-value {{
      /* line-height must exceed ~1.2 or wrapped lines collide at this size */
      font-size: clamp(21px, 2.1vw, 29px); font-weight: 700;
      line-height: 1.28; color: {INK};
      margin-top: 5px; letter-spacing: -0.02em;
      overflow-wrap: anywhere; word-break: break-word;
  }}
  .ac-kpi .ac-sub {{
      font-size: 12px; color: {MUTED}; margin-top: 6px; line-height: 1.45;
      overflow-wrap: anywhere; word-break: break-word;
  }}
  .ac-delta-pos {{ color: {ACCENT}; font-weight: 600; }}
  .ac-delta-neg {{ color: {RED}; font-weight: 600; }}

  .ac-sowhat {{
      border-left: 3px solid {ACCENT}; background: {ACCENT_SOFT};
      border-radius: 0 10px 10px 0; padding: 12px 16px; margin: 10px 0 16px 0;
      font-size: 13.5px; color: {INK}; line-height: 1.62;
      overflow-wrap: break-word;
  }}
  .ac-card, .ac-rec {{ overflow-wrap: break-word; word-break: break-word; }}
  .ac-card *, .ac-rec * {{ max-width: 100%; }}
  .ac-sowhat b {{ color: {ACCENT}; }}
  .ac-sowhat.ac-warn {{ border-left-color: {AMBER}; background: #FDF6E7; }}
  .ac-sowhat.ac-warn b {{ color: {AMBER}; }}

  .ac-badge {{
      display: inline-block; max-width: 100%; font-size: 10.5px; font-weight: 600;
      letter-spacing: .04em; text-transform: uppercase;
      background: #EEF1F6; color: {MUTED}; border-radius: 999px;
      padding: 3px 10px; margin: 3px 0 3px 8px;
      line-height: 1.5; overflow-wrap: break-word;
  }}
  .ac-badge.ac-live {{ background: {ACCENT_SOFT}; color: {ACCENT}; }}
  .ac-badge.ac-sim {{ background: #FDF6E7; color: {AMBER}; }}

  .ac-rule {{ border: none; border-top: 1px solid {LINE}; margin: 22px 0 14px; }}

  .ac-rec {{
      border: 1px solid {LINE}; border-left-width: 3px; border-radius: 0 12px 12px 0;
      padding: 13px 16px; margin-bottom: 10px; background: {SURFACE};
  }}
  .ac-rec h4 {{ margin: 0 0 5px 0; font-size: 14.5px; line-height: 1.4; }}
  .ac-rec p {{ margin: 0 0 6px 0; font-size: 12.8px; color: {MUTED};
      line-height: 1.55; }}
  .ac-rec .ac-impact {{ font-size: 12.5px; color: {INK}; font-weight: 500;
      line-height: 1.5; }}

  div[data-testid="stTabs"] button {{ font-size: 13.5px; font-weight: 500; }}
  /* long tab labels were wrapping into each other */
  div[data-testid="stTabs"] button p {{
      font-size: 13.5px; white-space: nowrap; overflow: hidden;
      text-overflow: ellipsis; }}
  div[data-testid="stDataFrame"] div[role="gridcell"] {{
      white-space: normal !important; line-height: 1.45; }}
  div[data-testid="stMetricValue"] {{ font-size: 24px; }}
  .ac-muted {{ color: {MUTED}; font-size: 12.5px; }}
    :focus-visible {{ outline: 3px solid #08694f; outline-offset: 3px; }}
    @media (max-width: 600px) {{
        div[data-testid="stMainBlockContainer"] {{ padding-left: 1rem; padding-right: 1rem; }}
        div[data-testid="stMetricValue"] {{ font-size: 21px; }}
        div[data-testid="stCaptionContainer"] {{ overflow-wrap: anywhere; }}
    }}
    @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{ scroll-behavior: auto !important; animation-duration: 0.01ms !important; }}
    }}
</style>
"""


def css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
def badge(text: str = "Prototype simulation — live integration planned for production",
          kind: str = "sim") -> str:
    """Inline label marking a simulated or estimated feature."""
    cls = "ac-badge ac-live" if kind == "live" else "ac-badge ac-sim"
    return f'<span class="{cls}">{text}</span>'


def kpi(label: str, value: str, sub: str = "", delta: str = "",
        positive: bool | None = None) -> None:
    """
    A single figure with its interpretation. ``sub`` is mandatory in practice —
    an unexplained number violates the "so what?" rule.
    """
    d = ""
    if delta:
        cls = "ac-delta-pos" if positive else "ac-delta-neg"
        d = f'<span class="{cls}">{delta}</span> '
    st.markdown(
        f'<div class="ac-card ac-kpi"><div class="ac-label">{label}</div>'
        f'<div class="ac-value">{value}</div>'
        f'<div class="ac-sub">{d}{sub}</div></div>', unsafe_allow_html=True)


def so_what(finding: str, action: str, warn: bool = False) -> None:
    """The platform's core pattern: a measured fact, then what to do about it."""
    cls = "ac-sowhat ac-warn" if warn else "ac-sowhat"
    st.markdown(f'<div class="{cls}"><b>So what?</b> {finding} &nbsp;→&nbsp; '
                f'<b>{action}</b></div>', unsafe_allow_html=True)


def rec(priority: str, title: str, action: str, impact: str,
        colour: str | None = None) -> None:
    c = colour or {"urgent": RED, "high": AMBER, "medium": BLUE,
                   "opportunity": ACCENT}.get(priority, MUTED)
    st.markdown(
        f'<div class="ac-rec" style="border-left-color:{c}">'
        f'<h4>{title}</h4><p>{action}</p>'
        f'<div class="ac-impact">📈 {impact}</div></div>', unsafe_allow_html=True)


def rule() -> None:
    st.markdown('<hr class="ac-rule">', unsafe_allow_html=True)


def section(title: str, sub: str = "", simulated: bool = False) -> None:
    b = badge() if simulated else ""
    st.markdown(f"### {title}{b}")
    if sub:
        st.markdown(f'<div class="ac-muted">{sub}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
def style(fig: go.Figure, height: int = 340, title: str | None = None,
          legend: bool = True) -> go.Figure:
    """
    Apply house styling.

    The top margin is the one that matters: a 13 px title needs ~26 px of clear
    space above the plot, and the old 28 px total left the title sitting on the
    first data point. Titles are also allowed to wrap onto two lines, so the
    margin is sized for that.
    """
    top = 8
    if title:
        # 17 px per line, plus a 9 px gap — sized for up to two wrapped lines
        lines = 2 if len(title) > 54 else 1
        top = 9 + 17 * lines
    fig.update_layout(
        height=height, showlegend=legend,
        margin=dict(l=8, r=8, t=top, b=8),
        title=dict(text=title, font=dict(size=13, color=MUTED),
                   x=0, xanchor="left", y=1, yanchor="bottom",
                   pad=dict(t=2, b=0)) if title else None)
    return fig


def fmt_inr(x: float) -> str:
    a = abs(x)
    if a >= 1e7:
        return f"₹{x/1e7:.2f} Cr"
    if a >= 1e5:
        return f"₹{x/1e5:.2f} L"
    if a >= 1e3:
        return f"₹{x/1e3:.1f}K"
    return f"₹{x:,.0f}"


def fmt_num(x: float, dp: int = 0) -> str:
    return f"{x:,.{dp}f}"


def delta_pct(before: float, after: float) -> tuple[str, bool]:
    if abs(before) < 1e-9:
        return ("—", True)
    p = 100.0 * (after - before) / before
    return (f"{p:+.0f}%", p >= 0)
