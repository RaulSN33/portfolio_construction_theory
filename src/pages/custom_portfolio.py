from datetime import date

import pandas as pd
import streamlit as st

from PortfolioBacktester.entinties import NaiveBacktest
from PortfolioBacktester.modules.performance_functions import summary_stats

from src.backend.backend import DownloadError, load_market_data, parse_tickers, _download
from src.dashboard.backtest_portfolio_dashboard import (
    # render_analysis_controls,
    # render_attribution_controls,
    # render_backtest_section,
    # render_chart,
    render_header,
    area_plot,
    # render_metrics,
    # render_multifactor_attribution_section,
    render_sidebar,
    # render_tables,
)
from src.dashboard.frontier_dashboard import render_backtest_section
# from src.pages.efficient_frontier import today_str
# from src.portfolio_construction.frontier import compute_efficient_frontier
# from src.portfolio_construction.multifactor_performance_attribution import (
#     compute_multifactor_attribution,
# )
# from src.portfolio_construction.optimizations import compute_constrained_frontier, custom_weights_stats

# ── Sidebar inputs ────────────────────────────────────────────────────────────
inputs = render_sidebar()

portfolio_weights = inputs.copy()
stocks_in_portfolio = inputs.index
stocks_in_portfolio = tuple(stocks_in_portfolio)
start_date = inputs.columns[0]
start_date = start_date.strftime("%Y-%m-%d")
# portfolio_weights = portfolio_weights.set_index()

# ── Static header ─────────────────────────────────────────────────────────────
render_header()

st.dataframe(inputs)
today_str = str(date.today().strftime("%Y-%m-%d"))


# st.markdown(portfolio_weights.columns, unsafe_allow_html=True)
# st.markdown(start_date, unsafe_allow_html=True)
# st.markdown(today_str, unsafe_allow_html=True)
# st.markdown(stocks_in_portfolio, unsafe_allow_html=True)
# st.markdown(start_date, unsafe_allow_html=True)
with st.spinner(f"Downloading data for: {', '.join(stocks_in_portfolio)}…"):
    try:
        prices, returns, valid_stocks = _download(
            stocks_in_portfolio,
            start_date,
            today_str,
        )
    except DownloadError as e:
        st.error(f"Download failed: {e}")
        st.stop()
    except ValueError as e:
        st.error(str(e))
        st.stop()
st.dataframe(prices)
name = "custom_portfolio"
cumulative = {}
all_metrics = []
backtested_daily_weights = {}
bt = NaiveBacktest(
            start_date=start_date,
            end_date=today_str,
            signals_df=portfolio_weights,
            asset_prices=prices,
            initial_capital=1,
        )
bt._run_backtest()
# bt._asset_returns()
# st.dataframe(bt.asset_prices)
# st.dataframe(bt.portfolio_returns)
cumulative[name] = bt.price_simulation
cumulative[name].iloc[0] = 1

metrics = summary_stats(bt.portfolio_returns, periods_per_year=252)
metrics.index = [name]
all_metrics.append(metrics)

# st.markdown(name)
backtested_daily_weights[name] = bt._reweight_daily_weights(bt.backtested_daily_weights)

metrics_df = pd.concat(all_metrics)

# st.dataframe(metrics_df)

render_backtest_section(cumulative, metrics_df, start_date)

st.pyplot(bt.performance_plots())

area_plot(bt.backtested_daily_weights)




