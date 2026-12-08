"""
frontier_dashboard.py
------------
Streamlit / Plotly UI layer.
All page configuration, CSS injection, sidebar rendering, metric cards,
data tables, and chart building live here.
"""
from __future__ import annotations

from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from numpy import zeros_like, repeat, array

from src.portfolio_construction.frontier import FrontierResults, sharpe
from src.portfolio_construction.optimizations import ConstrainedResults, CustomResults

# ── Colour palette ───────────────────────────────────────────────────────────

COLORS = {
    "frontier": "#888888",
    "frontier_constrained": "#4e8bc4",
    "cml": "#ff6b6b",
    "assets": "#7ec8e3",
    "gmv": "#f0e68c",
    "gmv_constrained": "#ffa94d",
    "tangency": "#90ee90",
    "tangency_constrained": "#69d2e7",
    "rf": "#ff6b6b",
    "ew": "#c9a0ff",
}
_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
  }
  h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; }

  /* Metric cards */
  div[data-testid="metric-container"] {
    border-radius: 6px;
    padding: 12px 16px;
  }
  div[data-testid="metric-container"] label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
  }
  div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 22px;
  }

  /* Dataframe */
  .stDataFrame { border-radius: 6px; }
  .stDataFrame th {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.07em;
  }
</style>
"""


# ── Page setup ───────────────────────────────────────────────────────────────

def setup_page() -> None:
    st.set_page_config(
        page_title="Backtest your own portfolio",
        page_icon="📈",
        layout="wide",
    )
    st.markdown(_CSS, unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────

def render_sidebar() -> dict:
    with st.sidebar:

        st.markdown("## ⚙️ Data Source")
        st.markdown("---")

        # default_ticker_df = pd.DataFrame({
        #     "tickers": [
        #         "F", "PFE", "CVX", "WMT", "SBUX", "AMZN", "DIS", "COST", "MMM"
        #     ],
        #     "weights": [None] * 9
        # })

        st.title("Choose your portfolio")

        uploaded_file = st.file_uploader("Upload your portfolio", type=["xlsx", "xls"])

        if uploaded_file is not None:
            df = pd.read_excel(uploaded_file, index_col=0, parse_dates=True)
            # df.columns
            st.success(f"File Ready!: {uploaded_file.name}")
            # st.dataframe(df)

    return df


# ── Header ───────────────────────────────────────────────────────────────────

def render_header() -> None:
    st.markdown("# Backtest your own portfolio")
    st.markdown("*Please upload a portfolio*")
    st.markdown("---")

def area_plot(daily_weights) -> None:
    fig = go.Figure()

    # Loop through each stock column and add a stacked area trace
    for stock in daily_weights.columns:
        fig.add_trace(
            go.Scatter(
                x=daily_weights.index,
                y=daily_weights[stock],
                name=stock,
                mode="lines",
                stackgroup="one",  # Stacks all stocks on top of each other
                line=dict(
                    width=0.5
                ),  # Thin border lines keep daily fluctuations clean
                hovertemplate="%{y:.1%}<extra>%{fullData.name}</extra>",
            )
        )

    fig.update_layout(
        title="Daily Portfolio Allocation Weights",
        xaxis_title="Date",
        yaxis_title="Portfolio Weight",
        yaxis=dict(
            tickformat=".0%",  # Formats 0.40 as 40% (remove if your values are already 0-100)
            #range=[0, 1],  # Locks Y-axis from 0% to 100%
        ),
        hovermode="x unified",  # Shows all stock weights for a given date in one tooltip
        template="plotly_white",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )

    st.plotly_chart(fig, use_container_width=True)
