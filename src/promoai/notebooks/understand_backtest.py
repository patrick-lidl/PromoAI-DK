# Databricks notebook source

import pandas as pd
import plotly.graph_objects as go
from infrastructure_api import DataManager
from infrastructure_api.config_manager import load_configs

import promoai.utils.columns as c


def plot_backtest(backtest_full_prediction, item, config):
    current_backtest = backtest_full_prediction[backtest_full_prediction[c.SRC_ORIG_ITEM_NR] == item]

    current_backtest = current_backtest.sort_values(c.DATE)
    first_pred_date = current_backtest[c.DATE].iloc[0]

    fig = go.Figure()

    # plot median and actual
    median = current_backtest[current_backtest[c.QUANTILE] == 0.5]

    fig = fig.add_trace(
        go.Scatter(
            x=median[c.DATE],
            y=median[c.PREDICTION],
            line=dict(color="rgb(0,100,80)"),
            mode="lines",
            showlegend=False,
        ),
    )

    lower = current_backtest[current_backtest[c.QUANTILE] == config.lower_interval][c.PREDICTION]
    upper = current_backtest[current_backtest[c.QUANTILE] == config.upper_interval][c.PREDICTION]

    fig = fig.add_trace(
        go.Scatter(
            x=pd.concat([median[c.DATE], median[c.DATE][::-1]]),
            y=pd.concat([upper, lower[::-1]]),  # upper, then lower reversed
            fill="toself",
            fillcolor="rgba(0,100,80,0.2)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            showlegend=False,
        ),
    )

    fig = fig.add_trace(
        go.Scatter(
            x=median[c.DATE],
            y=median[c.PURCHASES],
            marker=dict(color="black"),
            mode="markers",
            showlegend=False,
        ),
    )

    fig = fig.update_xaxes(tickfont={"size": 20})
    fig = fig.update_yaxes(tickfont={"size": 20})

    fig = fig.add_vline(x=first_pred_date, line_width=3, line_dash="dash", line_color="black")

    fig = fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
    return fig


# COMMAND ----------


config = load_configs("Promo")
data_manager = DataManager()
backtest_full_prediction = data_manager.load("backtest_full_prediction")
aggregate_backtest_results = data_manager.load("aggregate_backtest_results")

# COMMAND ----------

src_item = None

# COMMAND ----------

aggregate_backtest_results

# COMMAND ----------

fig = plot_backtest(backtest_full_prediction, src_item, config)
fig.show()

# COMMAND ----------
