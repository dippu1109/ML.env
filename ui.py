"""Shared look and feel for every ML.env page."""
import matplotlib.pyplot as plt
import streamlit as st

BG = "#0E1117"
SIDEBAR = "#0B0E14"
CARD = "#161B22"
BORDER = "#30363D"
TEXT = "#E6EDF3"
MUTED = "#8B949E"
ACCENT = "#7C83FD"
ACCENT_SOFT = "#B8BCFF"

_CSS = f"""
<style>
#MainMenu, footer {{visibility: hidden;}}
.block-container {{padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1200px;}}
section[data-testid="stSidebar"] {{background: {SIDEBAR}; border-right: 1px solid #21262D;}}
div[data-testid="stMetric"] {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px 16px;
}}
div[data-testid="stMetricLabel"] p {{color: {MUTED}; font-size: .85rem;}}
button[data-baseweb="tab"] {{font-weight: 600;}}
.ml-hero {{
    background: linear-gradient(135deg, #1C2140 0%, {CARD} 70%);
    border: 1px solid {BORDER}; border-radius: 16px; padding: 1.5rem 1.7rem; margin-bottom: 1rem;
}}
.ml-hero h1 {{margin: 0; font-size: 2rem; letter-spacing: -0.02em;}}
.ml-hero p {{color: {MUTED}; margin: .4rem 0 0 0; font-size: 1.02rem;}}
.ml-pill {{
    display: inline-block; padding: 3px 11px; margin: 10px 6px 0 0; border-radius: 999px;
    font-size: .78rem; border: 1px solid {BORDER}; color: #C9D1D9; background: {BG};
}}
.ml-pill.accent {{border-color: {ACCENT}; color: {ACCENT_SOFT};}}
.ml-empty {{
    border: 1px dashed {BORDER}; border-radius: 14px; padding: 2.2rem 1rem;
    text-align: center; color: {MUTED}; background: {CARD};
}}
.ml-empty h3 {{color: {TEXT}; margin: .3rem 0;}}
</style>
"""


def setup():
    """Call once, right after st.set_page_config."""
    st.markdown(_CSS, unsafe_allow_html=True)
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": CARD,
        "savefig.facecolor": BG,
        "axes.edgecolor": BORDER,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "axes.grid": True,
        "grid.color": "#21262D",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
        "legend.frameon": False,
    })


def hero(title, icon, summary, pills):
    """Page header card. pills: list of (text, accent_bool)."""
    chips = "".join(
        f'<span class="ml-pill{" accent" if accent else ""}">{text}</span>'
        for text, accent in pills
    )
    st.markdown(
        f'<div class="ml-hero"><h1>{icon} {title}</h1><p>{summary}</p>{chips}</div>',
        unsafe_allow_html=True,
    )


def empty_state(icon, title, text):
    st.markdown(
        f'<div class="ml-empty"><div style="font-size:2rem">{icon}</div>'
        f"<h3>{title}</h3><div>{text}</div></div>",
        unsafe_allow_html=True,
    )


def metrics(items):
    """items: list of (label, value_string)."""
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        col.metric(label, value)


def note(kind, text):
    """kind: 'good' | 'info' | 'warn' | 'bad'."""
    {"good": st.success, "info": st.info, "warn": st.warning, "bad": st.error}[kind](text)


def section(title, caption=None):
    st.markdown(f"#### {title}")
    if caption:
        st.caption(caption)


def figure(figsize=(5.5, 4)):
    return plt.subplots(figsize=figsize)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)
