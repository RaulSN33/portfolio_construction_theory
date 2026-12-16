import pandas as pd
import riskfolio as rp
from src.portfolio_construction.optimizations import CustomResults
from src.portfolio_construction.frontier import (
    port_return,
    port_volatility,
    sharpe
)
import streamlit as st


def compute_hrp_weights(
        returns,
        miu,
        sigma
):

    # Building the portfolio object
    port = rp.HCPortfolio(returns=returns)

    # Estimate optimal portfolio:

    model='HRP' # Could be HRP or HERC
    # model='HERC' # Could be HRP or HERC
    codependence = 'pearson' # Correlation matrix used to group assets in clusters
    rm = 'MV' # Risk measure used, this time will be variance
    rf = 0 # Risk free rate
    linkage = 'single' # Linkage method used to build clusters
    max_k = 10 # Max number of clusters used in two difference gap statistic, only for HERC model
    leaf_order = True # Consider optimal order of leafs in dendrogram

    w = port.optimization(model=model,
                          codependence=codependence,
                          rm=rm,
                          rf=rf,
                          linkage=linkage,
                          max_k=max_k,
                          leaf_order=leaf_order)
    # print(w)
    # st.dataframe(w)
    w = w.values.reshape(-1)

    port_miu = port_return(w, miu)
    port_sigma = port_volatility(w, sigma)

    return CustomResults(
        w_custom=w,
        custom_std=port_sigma,
        custom_ret=port_miu,
    )