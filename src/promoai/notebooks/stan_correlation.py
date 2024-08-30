# Databricks notebook source

import plotly.express as px
import plotly.graph_objects as go
from infrastructure_api import DataManager
from infrastructure_api.config_manager import load_configs
from promo_model import PromoModel

import promoai.utils.columns as c


def plot_diagnostics(data_manager):
    data = data_manager.load("mcmc_correlation")
    data = data.reset_index(drop=True)
    data = data.iloc[data[c.CORRELATION].abs().sort_values(ascending=False).index]
    return data


def plot_correlation(data_manager, variable_1, variable_2, index_1, index_2) -> go.Figure:
    variable_1_df = data_manager.load(variable_1)
    variable_2_df = data_manager.load(variable_2)

    if variable_1 in PromoModel.DIMENSIONALITY_MAPPING.keys():
        variable_1_index = PromoModel.DIMENSIONALITY_MAPPING[variable_1]
        variable_1_df = variable_1_df[variable_1_df[variable_1_index] == index_1]

    if variable_2 in PromoModel.DIMENSIONALITY_MAPPING.keys():
        variable_2_index = PromoModel.DIMENSIONALITY_MAPPING[variable_2]
        variable_2_df = variable_2_df[variable_2_df[variable_2_index] == index_2]

    df = variable_1_df.merge(variable_2_df, on=["DRAWS"])

    fig = px.scatter(x=df["VALUE_x"], y=df["VALUE_y"])
    fig.update_layout(xaxis_title=variable_1, yaxis_title=variable_2)
    return fig


# COMMAND ----------

config = load_configs("Promo")
data_manager = DataManager()


# COMMAND ----------

# Diagnostics
data = plot_diagnostics(data_manager)
data.head(50)

# COMMAND ----------

data[
    (data["PARAMETER_1"] == "product_promo_elasticity_modelled")
    & (data["PARAMETER_2"] == "product_promo_elasticity_modelled_intercept")
]["CORRELATION"].describe()


# COMMAND ----------

data[
    (data["PARAMETER_1"] == "product_promo_elasticity_modelled_intercept")
    | (data["PARAMETER_2"] == "product_promo_elasticity_modelled_intercept")
]

# COMMAND ----------

correlation_data = data_manager.load("correlation")
correlation_data = correlation_data[correlation_data["INDEX"] == "1,2"]
correlation_data["INDEX"].unique()
px.histogram(correlation_data["VALUE"])


# COMMAND ----------

variable_1 = "product_promo_elasticity_modelled_intercept"
variable_2 = "product_promo_elasticity_modelled"

index_1 = "7001440"
index_2 = "7001440"

fig = plot_correlation(data_manager, variable_1, variable_2, index_1, index_2)


fig.show()


# COMMAND ----------

variable_1 = "product_promo_elasticity"
variable_2 = "product_promo_elasticity_intercept"

index_1 = "7003442"
index_2 = "7003442"

fig = plot_correlation(data_manager, variable_1, variable_2, index_1, index_2)


fig.show()
