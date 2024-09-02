import os
import string
from pathlib import Path
from shutil import copyfile
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objs as go
from infrastructure_api import DataManager
from infrastructure_api.config_manager import Config, load_configs
from IPython.display import display as display_ipython
from ipywidgets import HTML, GridBox, HBox, Layout, Output, VBox, Widget
from pandas.core.api import DataFrame, Series
from plotly.subplots import make_subplots

import promoai.utils.columns as c
from promoai.dashboard.widget_manager import WidgetManager, make_interactive
from promoai.promo_model import PromoModel
from promoai.utils.constants import ASSORTMENT, IN_OUT, ISO_YEAR_WEEK
from promoai.utils.misc import (
    convert_year_week_to_date,
    get_closest_value,
    get_train_date,
    make_columns_in_order,
)

BORDER = HTML('<div style="width: 20px; height: 10px; border: 1px solid black; opacity: 0;"></div>')

AMOUNT_COLUMNS = ["BEMERKUNG_WG_1", "BEMERKUNG_WG_2", "BEMERKUNG_WG_3"]

pd.set_option("future.no_silent_downcasting", True)


class WidgetsPromoAI(WidgetManager):
    """
    Noteworthy:
    * All methods that start with display_ are used in the notebook directly in the UI
        * They are never interactive, but contains interactive components
    * All methods that start with show_ are called in display and show a table or a plot
        * They are usually interactive and are updated whenever widgets are
    """

    # auxiliary widgets are only used to keep track of state of UI

    TOTAL_WIDGETS = ["TURNOVER_GOAL", "PV_GOAL"]
    AUXILIARY_WIDGETS = [
        "load_file",
        "file_name",
        "delete_file",
        "indicator_item_updated",
    ]

    # dropdown widgets that affect predictions (used to determine when to re-run predictions)
    MODEL_RELEVANT_DROPDOWN = [
        c.KAMPAGNE,
        c.FILIALPLAZIERUNG_INT,
        c.WERBEMITTEL_NAT,
        "start_day",
        "end_day",
    ]

    COLUMN_MAP = {
        c.BASELINE: [c.DEMAND, c.BASELINE],
        c.PURCHASES_PROMO: [c.DEMAND, c.PROMO],
        c.TURNOVER: [c.TURNOVER, c.BASELINE],
        c.PROMO_TURNOVER: [c.TURNOVER, c.PROMO],
        c.MARGIN: [c.MARGIN, c.BASELINE],
        c.PROMO_MARGIN: [c.MARGIN, c.PROMO],
        c.PERCENTAGE_MARGIN: [c.PERCENTAGE_MARGIN, c.BASELINE],
        c.PROMO_PERCENTAGE_MARGIN: [c.PERCENTAGE_MARGIN, c.PROMO],
        c.PRICE: [c.PRICE, c.BASELINE],
        c.PROMO_PRICE: [c.PRICE, c.PROMO],
        c.PROMO_DEPTH: [c.PROMO_PERCENTAGE, c.PROMO],
        c.PV: [c.PV, c.PROMO],
        "PV_EFFICIENCY_TOTAL": ["PV_EFFICIENCY_TOTAL", c.PROMO],
        "PV_EFFICIENCY_UPLIFT": ["PV_EFFICIENCY_UPLIFT", c.PROMO],
        c.UPLIFT: [c.UPLIFT, c.PROMO],
        c.PURCHASES_BY_STORE: [c.PURCHASES_BY_STORE, c.BASELINE],
        c.PROMO_PURCHASES_BY_STORE: [c.PURCHASES_BY_STORE, c.PROMO],
        "TOTAL_AMOUNT_UNITS": ["TOTAL_AMOUNT_UNITS", c.PROMO],
        "SALES_QUOTA_PERCENTAGE": ["SALES_QUOTA_PERCENTAGE", c.PROMO],
    }

    PRODUCT_INFORMATION_COLUMNS = [
        c.SRC_ORIG_ITEM_NR,
        c.CATEGORY_1,
        c.CATEGORY_2,
        c.ITEM_SHORT_DESCRIPTION,
        c.SUPPLIER,
        c.UNITSIZE,
        "SRC_FAMILYGRP_CD",
        c.CASE_SIZE,
        c.CASE_FACTOR,
        c.BUYING_CURRENCY,
        c.PRICE_BUYING,
        c.PRICE_BUYING_ORIGINAL_CURRENCY,
        c.SUPPLIER,
        c.DAT_VALID_UNTIL,
        c.VAT,
    ]

    RENAME_FOR_EXCEL = {
        c.SRC_ORIG_ITEM_NR: "Art Nr",
        c.ITEM_SHORT_DESCRIPTION: "Art NAT",
        c.CATEGORY_1: "Listungsart",
        c.DATE: "Week",
        c.CASE_SIZE: "KI",
        c.CASE_FACTOR: "PF",
        c.PURCHASES_PROMO: "Menge",
        c.PRICE: "VK Alt",
        c.PROMO_PRICE: "VK Neu",
        c.TURNOVER: "Baseline turnover",
        c.PROMO_TURNOVER: "Umsatz",
        c.PROMO_MARGIN: "Rohertrag",
    }

    REVERSE_RENAME_FOR_EXCEL = {v: k for k, v in RENAME_FOR_EXCEL.items()}
    COLUMN_ORDER_OUTPUT = [
        c.SRC_ORIG_ITEM_NR,
        c.ITEM_SHORT_DESCRIPTION,
        c.CATEGORY_1,
        c.KAMPAGNE,
        c.DATE,
        "start_day",
        "end_day",
        c.UNITSIZE,
        "CASE_SIZE_DEC",
        "CASE_FACTOR_EURO",
        "SRC_FAMILYGRP_CD",
        c.SUPPLIER,
        c.PURCHASES_PROMO,
        c.PRICE_BUYING_ORIGINAL_CURRENCY,
        c.BUYING_CURRENCY,
        c.PRICE_BUYING,
        c.PRICE,
        c.PROMO_PRICE,
        "VK_BEMERKUNG",
        c.PROMO_TURNOVER,
        c.PROMO_MARGIN,
    ]

    def __init__(self, widget_input: Config) -> None:
        self.config = load_configs(["pipelines/Promo", "pipelines/BaselineDemandModel"])

        self.set_data_manager()

        self.promo_model: PromoModel = self.data_manager.load("promo_model")
        self.non_promo_price_in_out: DataFrame = self.data_manager.load("non_promo_price_in_out")
        self.item_info: DataFrame = self.data_manager.load("active_item_info")

        historical_promo_predictions = self.data_manager.load("historical_promo_predictions")
        preprocessed_data = self.data_manager.load("preprocessed_data")

        self.historical_promo_predictions = (
            preprocessed_data[[c.SRC_ORIG_ITEM_NR, c.DATE, c.PURCHASES, c.PRICE]]
            .merge(
                self.promo_model.baseline_demand[[c.SRC_ORIG_ITEM_NR, c.DATE, c.BASELINE]],
                on=[c.SRC_ORIG_ITEM_NR, c.DATE],
                validate="1:1",
                how="outer",
            )
            .merge(
                historical_promo_predictions.drop(columns=[c.PURCHASES, c.BASELINE, c.PRICE], errors="ignore"),
                on=[c.SRC_ORIG_ITEM_NR, c.DATE],
                validate="1:1",
                how="left",
            )
        )
        self.historical_promo_predictions[c.IS_PROMO] = self.historical_promo_predictions[c.IS_PROMO].fillna(False)

        # will speed up prediction
        self.promo_model.baseline_demand = self.promo_model.baseline_demand.query(f"{c.DATE} > '{self.train_date}'")

        super().__init__(widget_input)
        self.load_widgets_extra()

        self.output_df: DataFrame = pd.DataFrame()
        self.kpi_tables: dict[str, DataFrame] = {}

        # self.data_grid = RegularTableWidget(
        #    pd.DataFrame([0])  # , header_visibility="column", base_row_size=30, auto_fit_columns=True
        # )

        self.demand_line = go.FigureWidget()
        self.demand_by_promo = go.FigureWidget()

        self.data_grid = Output()

        self.base_path = Path("/dbfs/FileStore/dashboard_data" if Path("/databricks").is_dir() else "dashboard_data")

    def set_data_manager(self):
        self.train_date = get_train_date()
        for _ in range(10):
            os.environ["TRAIN_DATE"] = self.train_date.strftime("%Y-%m-%d")
            self.data_manager = DataManager()
            if self.data_manager.check_path_exists("promo_model"):
                break
            else:
                self.train_date = self.train_date - pd.to_timedelta(7, "d")

    def load_widgets_extra(self):
        """
        Some widgets require data to be setup, this involves prices, dates and items in scope
        """
        self.update_options(c.SRC_ORIG_ITEM_NR, self.promo_model.products_in_scope)

        all_dates = [
            (self.train_date + pd.to_timedelta(prediction_week, "w")).strftime(ISO_YEAR_WEEK)
            for prediction_week in range(1, self.config.timesteps_to_predict + 1)
        ]
        self.update_options(c.DATE, all_dates)
        self.update_value(c.DATE, all_dates[8])

    def setup_interactions(self):
        """
        Run once when setting up the interactivity and then all the methods called here
        will be active callbacks
        """
        # By default, all interactions run during setup. We want some interactions to run during setup
        # and some not, and we determine this by using the initial run toggle
        self.initial_run = True

        # NOTE: order of statement is important since they will be run in order
        # we first run update for item and then for price, which means that whenever we update
        # an item, both will be run

        self.update()
        self.add_item()
        self.remove_item()
        self.reset_dropdowns()

        self.delete_file()
        self.load_file()

        self.update_all_amount_columns()
        self.update_total_amount()

        self.calculate_demand_line()
        self.calculate_demand_by_promo()
        self.calculate_item_level_information()

        # turn of initial run, this function should not run after setup
        self.initial_run = False

    @make_interactive("update")
    def update(self):
        """
        Most important function of the class
        It is run every time you click the update button
        """
        # new files may be saved, so every time we click update we want new files to be shown
        self.update_options("file_name", self.get_all_files())

        item = self.get_value(c.SRC_ORIG_ITEM_NR)

        # NOTE: self.active_item MUST be updated only if item is in scope, otherwise we will have bugs
        if item not in self.promo_model.products_in_scope:
            return None
        self.active_item = item

        if self.initial_run:
            new_item = new_binary_factors = new_price = True
        else:
            new_item = self.previous_values[c.SRC_ORIG_ITEM_NR] != self.active_item
            new_price = self.previous_values[c.PRICE] != self.get_value(c.PRICE)
            new_binary_factors = any(
                [
                    (self.previous_values[binary_factor] != self.get_value(binary_factor))
                    for binary_factor in self.MODEL_RELEVANT_DROPDOWN
                ]
            )

        # update all data that is dependent only on the item
        if new_item:
            self.create_current_historical_promo_predictions(item)
            self.create_current_item_information()
            self.create_current_data()
            self.toggle("indicator_item_updated")
            self.update_options(c.PRICE, self.current_data[c.PROMO_PRICE].unique())
            self.update_value(c.PRICE, self.get_optimal_margin_price())

        elif new_binary_factors:
            self.create_current_data()

        # regardless of whether price has changed or not, we need to update the current data with the new price
        # this means that the new price is either what the user selected or the optimal price (case when item updated)
        self.select_current_price()

        if new_item | new_price | new_binary_factors:
            self.update_value(
                c.PURCHASES_PROMO,
                int(self.current_data_with_price[c.PURCHASES_PROMO].iloc[0]),
            )
        else:
            self.current_data_with_price[c.PURCHASES_PROMO] = self.get_value(c.PURCHASES_PROMO)
            self.current_data_with_price = self.calculate_financials(self.current_data_with_price)

        self.previous_values = self.get_all_values(lowercase=False)

    def create_current_historical_promo_predictions(self, item):
        self.current_historical_promo_predictions = self.historical_promo_predictions.query(
            f"{c.SRC_ORIG_ITEM_NR} == '{item}'"
        )

    def update_possible_prices(self):
        self.update_options(c.PRICE, self.current_data[c.PROMO_PRICE].unique())

    def translate_dropdown_to_model_parameters(self) -> dict[str, int]:
        """
        Model takes binary variables that are created from the dropdowns
        They are here taken from the dropdow and returned as a dictionary
        which could be passed ad kwarg to the predict function
        """
        on_gable = "Gondelkopf" in self.get_value(c.FILIALPLAZIERUNG_INT)
        on_gable |= "Gondelkopf-Kasse" in self.get_value(c.FILIALPLAZIERUNG_INT)

        is_pv_top_3 = self.get_value(c.WERBEMITTEL_NAT) == "PV_TOP_3"
        output: dict[str, Any] = {
            c.PAGE_ONE: self.get_value(c.KAMPAGNE) == "SID 1",
            c.BILLBOARD: is_pv_top_3,
            c.TV: is_pv_top_3,
            c.GABLE: on_gable,
        }

        return {key.lower(): int(value) for key, value in output.items()}  # type:ignore

    @make_interactive("add_item")
    def add_item(self) -> None:
        """
        Callback that adds the current item to list of output items
        """
        if self.initial_run:
            return None

        self.output_df = pd.concat([self.output_df, self.current_data_with_price])
        self.create_kpi_tables()
        self.save()

    @make_interactive("reset_dropdowns")
    def reset_dropdowns(self) -> None:
        """
        Reset all dropdowns to default values
        This does not set all widgets to default values, only the dropdowns
        """
        if self.initial_run:
            return None

        for widget_name in [
            "start_day",
            "end_day",
            "KAMPAGNE",
            "FILIALPLAZIERUNG_INT",
            "FILIALPLAZIERUNG_NAT",
            "WERBEMITTEL_INT",
            "WERBEMITTEL_NAT",
            "POS_HZ",
            "BEMERKUNG_1",
            "BEMERKUNG_2",
            "BEMERKUNG_3",
            "BEMERKUNG_4",
            "BEMERKUNG_5",
            "REGION",
            "REFERENCE_MATPRISKOLLEN",
            "VK_BEMERKUNG",
        ]:
            self.reload_default(widget_name)

    @make_interactive("remove_item")
    def remove_item(self) -> None:
        """
        Remove an item from the output
        """
        if self.initial_run:
            return None

        self.output_df = self.output_df[self.output_df[c.SRC_ORIG_ITEM_NR] != self.active_item]

        self.create_kpi_tables()

        self.save()

    def save(self) -> None:
        if "RELOAD_PREDICTION" not in self.output_df.columns:
            self.output_df["RELOAD_PREDICTION"] = 0
        else:
            self.output_df["RELOAD_PREDICTION"] = self.output_df["RELOAD_PREDICTION"].fillna(0)

        if file_name := self.get_value("file_name"):
            self.save_excel(
                file_name=file_name,
                data={
                    "output": make_columns_in_order(
                        self.output_df.rename(columns=self.RENAME_FOR_EXCEL),
                        self.COLUMN_ORDER_OUTPUT,
                    ),
                    **self.kpi_tables,
                },
            )

    @make_interactive("delete_file")
    def delete_file(self) -> None:
        """
        Deleted selected file
        NOTE: this will only delete it on databricks
        in order to truly delete it, you need to delete on databricks and during the same 15 min block delete locally
        """
        if self.initial_run:
            return None
        self.get_file_path(self.get_value("file_name")).unlink()

    def get_file_path(self, file_name: str) -> Path:
        file_name_real = file_name.lower().strip().replace(" ", "_")
        return self.base_path / f"{file_name_real}.xlsx"

    @make_interactive("load_file")
    def load_file(self) -> None:
        """
        Load already saved values from current file
        """
        if self.initial_run:
            return None

        self.output_df = (
            pd.read_excel(self.get_file_path(self.get_value("file_name")), sheet_name="output")
            .rename(columns=self.REVERSE_RENAME_FOR_EXCEL)
            .dropna(subset=[c.SRC_ORIG_ITEM_NR])
        )
        self.output_df[c.SRC_ORIG_ITEM_NR] = self.output_df[c.SRC_ORIG_ITEM_NR].astype(int).astype(str)

        if "RELOAD_PREDICTION" not in self.output_df.columns:
            self.output_df["RELOAD_PREDICTION"] = 0

        else:
            self.output_df["RELOAD_PREDICTION"] = (self.output_df["RELOAD_PREDICTION"].astype(str) == "1").astype(int)

        self.output_df = pd.concat(
            [
                self.output_df.query("RELOAD_PREDICTION == 0"),
                self.rescore_data(self.output_df.query("RELOAD_PREDICTION == 1")).assign(RELOAD_PREDICTION=0),
            ]
        )

        self.create_kpi_tables()

    def rescore_data(self, df: DataFrame) -> DataFrame:
        out = df.copy()

        out.columns = [column.upper() for column in list(out.columns)]

        out[c.DATE] = pd.to_datetime(out[c.DATE])
        out[c.SRC_ORIG_ITEM_NR] = df[c.SRC_ORIG_ITEM_NR].astype(str)

        out = self.promo_model.predict(out, predict_quantiles=True)

        df = df.drop(columns=[c.PURCHASES_PROMO]).merge(
            out[[c.SRC_ORIG_ITEM_NR, c.DATE, c.PURCHASES_PROMO]],
            on=[c.SRC_ORIG_ITEM_NR, c.DATE],
            how="left",
        )

        return df

    def create_kpi_tables(self) -> None:
        """
        Creates summary KPI table for all selected items
        """
        if self.output_df.empty:
            return None

        self.kpi_tables = {"kpi_table": self.output_df.copy()} | {
            f"kpi_table_{category}": self.output_df.query(f"{c.CATEGORY_1} == '{category}'")
            for category in [ASSORTMENT, IN_OUT]
        }

        self.kpi_tables = {name: self.format_output_table(table) for name, table in self.kpi_tables.items()}

    def show_widgets_to_main_ui(self) -> list[Widget]:
        return [value for key, value in self.widgets.items() if key not in self.AUXILIARY_WIDGETS + self.TOTAL_WIDGETS]

    @make_interactive("indicator_item_updated")
    def show_current_product_info(self) -> None:
        product_info_table_display = self.current_item_information[self.PRODUCT_INFORMATION_COLUMNS]

        product_info_table_display[c.PRICE_BUYING] = product_info_table_display[c.PRICE_BUYING].round(2)

        product_info_table_display = product_info_table_display.T
        product_info_table_display.columns = [""]
        product_info_table_display[""] = product_info_table_display[""].astype(str)
        product_info_table_display = product_info_table_display.reset_index()

        display_ipython(HTML(product_info_table_display.to_html(index=False, header=False)))

    @make_interactive(["update"])
    def show_item_kpis(self) -> None:
        kpi_table = self.format_kpi_table(self.current_data_with_price)
        display_ipython(HTML(kpi_table.to_html(index=False)))

    @make_interactive(["add_item", "remove_item", "load_file"])
    def show_outcome_vs_plan(self) -> None:
        pv_goal_string: str = self.get_value("PV_GOAL")
        turnover_goal_string: str = self.get_value("TURNOVER_GOAL")

        if not (pv_goal_string.isdigit() and turnover_goal_string.isdigit() and (not self.output_df.empty)):
            display_ipython(HTML(""))
            return None

        pv_goal = float(pv_goal_string)
        turnover_goal = float(turnover_goal_string)

        current_pv = self.output_df["PV"].sum()
        current_promo_turnover = self.output_df[c.PROMO_TURNOVER].sum()

        table = pd.DataFrame(
            columns=[c.PROMO_TURNOVER, c.PV],
            index=["GOAL", "PLANNED", "DELTA"],
            data=[
                [turnover_goal, pv_goal],
                [current_promo_turnover, current_pv],
                [current_promo_turnover - turnover_goal, current_pv - pv_goal],
            ],
        )
        display_ipython(HTML(table.to_html(index=True)))

    @make_interactive(["update"])
    def show_key_takeaways(self) -> None:
        messages = []
        if self.current_data_with_price[c.PROMO_MARGIN].iloc[0] < 0:
            messages.append("Negative margin")

        try:
            uncertainty = self.promo_model.uncertainty_by_item[self.active_item]
            messages.append(f"{uncertainty} uncertainty")
        except:  # noqa: E722
            pass

        number_of_promotions = len(self.current_historical_promo_predictions.query(f"{c.QUANTILE} == 0.5"))

        messages.append(f"Model has learnt from {number_of_promotions} promotion")

        try:
            latest_promo_price = (
                self.current_historical_promo_predictions.query(f"{c.QUANTILE} == 0.5")[c.PROMO_PRICE].tail(1).iloc[0]
            )
            messages.append(f"Latest promo price was {latest_promo_price}")
        except:  # noqa: E722
            pass

        display_ipython(HTML(f"<p>{'<br>'.join(messages)}</p>"))

    @make_interactive(["update", "turnover_instead_of_purchases"])
    def calculate_demand_by_promo(self) -> None:
        df = self.current_data.copy()
        turnover_instead_of_purchases = self.get_value("turnover_instead_of_purchases")
        price = self.get_value(c.PRICE)

        kpis = [c.PROMO_MARGIN] + ([c.TURNOVER_PROMO] if turnover_instead_of_purchases else [c.PURCHASES_PROMO])

        # when the promo price is the same as price, we could in theory see it as a non price promo, but for visual
        # purposes it is better to show the baseline so we can see the differences
        # NOTE: this is NOT relevant for IN_OUT
        condition = (df[c.CATEGORY_1] == ASSORTMENT) & (df[c.PROMO_PRICE] == df[c.PRICE])
        df[c.PURCHASES_PROMO] = df[c.PURCHASES_PROMO].where(~condition, df[c.BASELINE])
        df[c.PROMO_MARGIN] = df[c.PROMO_MARGIN].where(~condition, df[c.MARGIN])
        df[c.TURNOVER_PROMO] = df[c.PURCHASES_PROMO] * df[c.PROMO_PRICE]

        # only show prices which are inside the min and max promo dropdown range
        promo_depth = 1 - df[c.PROMO_PRICE] / df[c.PRICE]
        df = df[(promo_depth <= max(1 - price / df[c.PRICE].iloc[0], 0.3)) & (promo_depth >= 0)]

        fig = make_subplots(
            cols=len(kpis),
            rows=1,
            shared_xaxes=True,
            shared_yaxes=False,
            vertical_spacing=0.1,
            subplot_titles=[kpi.replace("_", " ").title() for kpi in kpis],
        )

        for col, kpi_to_plot in enumerate(kpis):
            df[kpi_to_plot] = df[kpi_to_plot].astype(int)
            data_to_plot = df.pivot(index=c.PROMO_PRICE, columns=c.QUANTILE, values=kpi_to_plot).reset_index()

            series_lower = data_to_plot[[self.config.upper_interval, self.config.lower_interval]].min(axis=1)
            series_upper = data_to_plot[[self.config.upper_interval, self.config.lower_interval]].max(axis=1)

            fig = fig.add_scatter(
                x=pd.concat([data_to_plot[c.PROMO_PRICE], data_to_plot[c.PROMO_PRICE][::-1]]),
                y=pd.concat([series_upper, series_lower[::-1]]),  # upper, then lower reversed
                fill="toself",
                fillcolor="#BBDBFF",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Uncertainty",
                col=col + 1,
                row=1,
            )

            fig = fig.add_scatter(
                x=data_to_plot[c.PROMO_PRICE],
                y=data_to_plot[0.5],
                line=dict(color="black"),
                mode="lines",
                col=col + 1,
                name="Median",
                row=1,
            )

        fig.update_layout(
            xaxis_showticklabels=True,
            xaxis2_showticklabels=True,
            showlegend=False,
            hovermode="x",
            margin=dict(l=50, r=50, t=50, b=50),
            template="none",
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        fig.update_xaxes(autorange="reversed", tickfont={"size": 20}, tickformat=".0fkr")
        fig.update_yaxes(tickfont={"size": 20})
        fig.add_vline(x=price, line_width=3, line_dash="dash", line_color="black")
        fig.update_xaxes(matches="x")

        self.update_widget_graph(self.demand_by_promo, fig)

    @make_interactive(["add_item", "remove_item", "load_file"])
    def show_output_kpis(self, category: Optional[str] = None) -> None:
        if self.kpi_tables:
            kpi_table = self.kpi_tables[f"kpi_table_{category}"] if category else self.kpi_tables["kpi_table"]
        else:
            kpi_table = pd.DataFrame()

        display_ipython(HTML(kpi_table.to_html(index=False)))

    @make_interactive(["add_item", "remove_item", "load_file"])
    def show_numbers_by_category(self) -> None:
        if not self.output_df.empty:
            numbers_by_category = (
                self.output_df.groupby([c.CATEGORY_1, c.CATEGORY_2]).size().reset_index().rename(columns={0: "Count"})
            )
        else:
            numbers_by_category = pd.DataFrame()
        display_ipython(HTML(numbers_by_category.to_html(index=False)))

    @make_interactive(["indicator_item_updated", "show_non_promos_in_graph"])
    def calculate_demand_line(self) -> None:
        EXTRA_COLUMNS = [c.TV, c.GABLE, c.BILLBOARD, c.IN_AD]

        item = self.get_value(c.SRC_ORIG_ITEM_NR)

        df = self.historical_promo_predictions.query(f"{c.SRC_ORIG_ITEM_NR} == '{item}'")[
            [
                c.DATE,
                c.PURCHASES,
                c.PURCHASES_PROMO,
                c.PRICE,
                c.PROMO_PRICE,
                c.IS_PROMO,
                c.CAMPAIGN_AMOUNT,
                c.COMMENT,
                c.START_DAY,
                c.END_DAY,
                c.TYPE,
                c.PREDICTION,
                c.BASELINE,
            ]
            + EXTRA_COLUMNS
        ]

        item_type = df[c.TYPE].iloc[-1]

        df[c.PRICE] = df[c.PRICE].round(2)

        df = df.sort_values(c.DATE)

        df[c.PURCHASES] = df[c.PURCHASES] - df[c.PURCHASES_PROMO].fillna(0)
        df[c.PURCHASES_PROMO] = df[c.PURCHASES_PROMO].where(df[c.IS_PROMO], np.nan)

        fig = make_subplots(
            rows=1,
            cols=2,
            shared_xaxes=True,
            shared_yaxes=False,
            subplot_titles=["Purchases", "Price"],
            vertical_spacing=0.1,
        )

        hover_template = "Purchases promo: %{y}<br>Year-Week: %{customdata[0]}<br>Extras: %{customdata[1]}<br>Campaign Amount: %{customdata[2]}<br>Comment: %{customdata[3]}<br>Days: %{customdata[4]}<extra></extra>"  # noqa: E501

        def _get_template_name(column: str) -> dict[str, str]:
            return {"name": column, "hovertemplate": column + ": %{y}"}

        if not self.get_value("show_non_promos_in_graph"):
            df = df[df[c.IS_PROMO]]

        df["YEAR_WEEK"] = df[c.DATE].dt.strftime("%G-%V")

        df["EXTRAS"] = (
            df[EXTRA_COLUMNS]
            .apply(lambda row: [col for col in row.index if row[col]], axis=1)
            .astype(str)
            .str.join(" ")
        )
        df["DAYS"] = df[c.START_DAY] + "-" + df[c.END_DAY]
        custom_data = df[["YEAR_WEEK", "EXTRAS", c.CAMPAIGN_AMOUNT, c.COMMENT, "DAYS"]].fillna(0).values

        if item_type == ASSORTMENT:
            fig.add_scatter(
                x=df[c.DATE],
                y=df[c.BASELINE],
                mode="lines",
                marker_color="purple",
                **_get_template_name("Baseline"),
                row=1,
                col=1,
            )

        fig.add_scatter(
            x=df[c.DATE],
            y=df[c.PURCHASES_PROMO],
            customdata=custom_data,
            hovertemplate=hover_template,
            mode="markers",
            marker_color="blue",
            row=1,
            col=1,
        )
        fig.add_scatter(
            x=df[c.DATE],
            y=df[c.PURCHASES],
            mode="markers",
            marker_color="green",
            **_get_template_name("Non-promo purchases"),
            row=1,
            col=1,
        )

        fig.add_scatter(
            x=df[c.DATE],
            y=df[c.PREDICTION],
            mode="markers",
            marker_color="red",
            **_get_template_name("Prediction purchases"),
            row=1,
            col=1,
        )

        hover_template_price = "Promo price: %{y}<br>Promo percentage: %{customdata[0]}%<extra></extra>"

        df[c.PROMO_DEPTH] = (1 - df[c.PROMO_PRICE] / df[c.PRICE]).fillna(0)
        custom_data_price = (df[[c.PROMO_DEPTH]] * 100).astype(int).values

        fig.add_scatter(
            x=df[c.DATE],
            y=df[c.PRICE],
            mode="lines",
            marker_color="green",
            **_get_template_name("Price"),
            row=1,
            col=2,
        )
        fig.add_scatter(
            x=df[c.DATE],
            y=df[c.PROMO_PRICE],
            mode="markers",
            marker_color="blue",
            name="Promo price",
            customdata=custom_data_price,
            hovertemplate=hover_template_price,
            row=1,
            col=2,
        )

        fig.update_layout(
            showlegend=False,
            legend_title_text="",
            title_text="",
            hovermode="x",
            margin=dict(l=50, r=50, t=50, b=50),
            template="none",
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        fig.update_xaxes(title_text=c.DATE, tickfont={"size": 20})
        fig.update_xaxes(matches="x")
        fig.update_yaxes(tickfont={"size": 20})

        self.update_widget_graph(self.demand_line, fig)

    @make_interactive(["add_item", "remove_item", "load_file"])
    def calculate_item_level_information(self) -> None:
        if self.initial_run:
            return None

        df_to_show = make_columns_in_order(
            self.output_df.rename(columns=self.RENAME_FOR_EXCEL),
            self.COLUMN_ORDER_OUTPUT,
        )
        df_to_show.columns = [column.title() for column in df_to_show.columns]  # type:ignore

        df_to_show = df_to_show if len(df_to_show) else pd.DataFrame([0])

        # self.data_grid.setData(df_to_show)

        self.data_grid.clear_output()
        with self.data_grid:
            display_ipython(df_to_show)

    def display_file_manager(self) -> VBox:
        return VBox(
            [
                HTML("<h2>File Manager</h2>"),
                HTML("<h3>Existing files</h3>"),
                HBox(
                    [
                        VBox(
                            [
                                self.get_widget("load_file"),
                                self.get_widget("delete_file"),
                            ]
                        ),
                        VBox(
                            [
                                self.get_widget("file_name"),
                            ]
                        ),
                    ]
                ),
            ]
        )

    def display_output(self) -> VBox:
        return VBox(
            [
                HTML("<h2>Output</h2>"),
                HBox(
                    [
                        VBox(
                            [
                                HTML("<h3>Total outcome vs goal</h3>"),
                                self.show_outcome_vs_plan(),
                            ]
                        ),
                        VBox(
                            [
                                HTML("<h3>Goal for week</h3>"),
                                *[value for key, value in self.widgets.items() if key in self.TOTAL_WIDGETS],
                            ]
                        ),
                    ]
                ),
                HBox(
                    [
                        VBox(
                            [
                                HTML("<h3>Summary statistics total</h3>"),
                                self.show_output_kpis(),
                            ]
                        ),
                        BORDER,
                        VBox(
                            [
                                HTML("<h3>Summary statistics Assortment</h3>"),
                                self.show_output_kpis(ASSORTMENT),
                            ]
                        ),
                        BORDER,
                        VBox(
                            [
                                HTML("<h3>Summary statistics In/Out</h3>"),
                                self.show_output_kpis(IN_OUT),
                            ]
                        ),
                        BORDER,
                        VBox(
                            [
                                HTML("<h3>Number of items by category</h3>"),
                                self.show_numbers_by_category(),
                            ]
                        ),
                    ]
                ),
                HTML("<h3>Item level information of all selected items</h3>"),
                self.data_grid,
            ]
        )

    def display_item(self) -> VBox:
        return VBox(
            [
                HBox(
                    [
                        VBox(
                            [
                                HTML("<h2>Item info</h3>"),
                                self.show_current_product_info(),
                            ]
                        ),
                        BORDER,
                        VBox(
                            [
                                HTML("<h2>Core KPIs</h3>"),
                                self.show_item_kpis(),
                            ]
                        ),
                        BORDER,
                        VBox(
                            [
                                HTML("<h2>Key takeaways</h3>"),
                                self.show_key_takeaways(),
                            ]
                        ),
                        BORDER,
                        VBox(
                            [
                                HTML("<h2>Controls</h3>"),
                                GridBox(
                                    self.show_widgets_to_main_ui(),
                                    layout=Layout(grid_template_columns="repeat(2, 320px)"),
                                ),
                            ]
                        ),
                    ]
                ),
                self.demand_by_promo,
                self.demand_line,
            ]
        )

    @staticmethod
    def display_main_title() -> HTML:
        return HTML("<h1>Promo AI</h1>")

    @make_interactive("update")
    def update_all_amount_columns(self) -> None:
        if not hasattr(self, "previous_purchases_promo"):
            self.previous_purchases_promo = 0

        new_purchases_promo = self.get_value(c.PURCHASES_PROMO) != self.previous_purchases_promo

        desired_sales_quota = self.config.desired_sales_quota
        current_category = self.current_item_information[c.CATEGORY_2].iloc[0]

        if current_category in desired_sales_quota:
            sales_quota_value = desired_sales_quota[current_category]
        else:
            sales_quota_value = desired_sales_quota["default"]

        if new_purchases_promo:
            for amount_column in AMOUNT_COLUMNS:
                required_kollis = (
                    self.config.required_kollis_not_in_ad[amount_column]
                    if self.get_value(c.KAMPAGNE) == "Ej i reklam"
                    else self.config.required_kollis_in_ad[amount_column]
                )

                units_required = max(
                    required_kollis * self.current_item_information[c.CASE_SIZE].iloc[0],
                    self.get_value(c.PURCHASES_PROMO) / (len(AMOUNT_COLUMNS) * sales_quota_value),
                )
                required_pallets = int(
                    np.ceil(
                        units_required
                        / (
                            self.current_item_information[c.CASE_SIZE].iloc[0]
                            * self.current_item_information[c.CASE_FACTOR].iloc[0]
                        )
                    )
                )

                self.update_value(amount_column, str(required_pallets))

        self.previous_purchases_promo = self.get_value(c.PURCHASES_PROMO)

    @make_interactive("update")
    def update_total_amount(self) -> None:
        total_amount = sum([float(self.get_value(column)) for column in AMOUNT_COLUMNS])
        self.update_value("TOTAL_AMOUNT", str(total_amount))

        self.current_data_with_price["TOTAL_AMOUNT_UNITS"] = (
            total_amount
            * float(self.current_item_information[c.CASE_FACTOR].iloc[0])
            * float(self.current_item_information[c.CASE_SIZE].iloc[0])
        )
        self.current_data_with_price["SALES_QUOTA_PERCENTAGE"] = (
            self.current_data_with_price[c.PURCHASES_PROMO] / self.current_data_with_price["TOTAL_AMOUNT_UNITS"]
        )

    def update_widget_graph(self, widget_figure: go.FigureWidget, new_figure: go.Figure) -> None:
        new_data = [
            {key: value if not isinstance(value, np.ndarray) else value.tolist() for key, value in trace.items()}
            for trace in new_figure.to_dict()["data"]
        ]

        widget_figure.layout = new_figure.layout

        for trace in new_data:
            if self.initial_run:
                widget_figure = widget_figure.add_scatter(**trace)
            else:
                selector = {"xaxis": trace["xaxis"]}  # type:ignore
                if "name" in trace:
                    selector["name"] = trace["name"]
                else:
                    selector["hovertemplate"] = trace["hovertemplate"]

                widget_figure = widget_figure.update_traces(**trace, selector=(selector))

    def create_current_item_information(self):
        item = self.get_value(c.SRC_ORIG_ITEM_NR)

        self.current_item_information = self.item_info.query(f"{c.SRC_ORIG_ITEM_NR} == '{item}'")
        if item in self.non_promo_price_in_out[c.SRC_ORIG_ITEM_NR].unique():
            non_promo_price_in_out = self.non_promo_price_in_out.query(f"{c.SRC_ORIG_ITEM_NR} == '{item}'")

            go.Table
            non_promo_price_in_out = non_promo_price_in_out[
                non_promo_price_in_out[c.DATE] == convert_year_week_to_date(self.get_value(c.DATE))
            ]
            self.current_item_information[c.PRICE] = non_promo_price_in_out[c.PRICE].iloc[0]

    def get_optimal_margin_price(self) -> float:
        return self.current_data.query(f"{c.QUANTILE} == 0.5").sort_values(c.PROMO_MARGIN)[c.PROMO_PRICE].iloc[-1]

    def select_current_price(self):
        df = self.current_data.copy()
        current_price = self.get_value(c.PRICE)

        df[c.PROMO_DEPTH] = (1 - df[c.PROMO_PRICE] / df[c.PRICE]).fillna(0)

        closest_price_to_current = get_closest_value(list(df[c.PROMO_PRICE]), current_price)

        df = df[(df[c.PROMO_PRICE] == closest_price_to_current) & (df[c.QUANTILE] == 0.5)]
        df[c.PROMO_PRICE] = current_price

        self.current_data_with_price = df

    def format_output_table(self, df: DataFrame) -> DataFrame:
        df[c.BUYING_COST_PROMO] = df[c.PRICE_BUYING] * df[c.PURCHASES_PROMO]
        df[c.BUYING_COST_BASELINE] = df[c.PRICE_BUYING] * df[c.BASELINE]

        # temporary fix until this has been propagated everywhere
        # TODO: remove this later
        df[c.VAT] = df[c.VAT].where(df[c.VAT] < 1, df[c.VAT] / 100)

        display_output = (
            df.assign(**{c.VAT_IN_MONEY: df[c.VAT] * df[c.TURNOVER]})[
                [
                    c.TURNOVER,
                    c.PROMO_TURNOVER,
                    c.PV,
                    c.PURCHASES_PROMO,
                    c.BASELINE,
                    c.MARGIN,
                    c.PROMO_MARGIN,
                    c.BUYING_COST_PROMO,
                    c.BUYING_COST_BASELINE,
                    c.VAT_IN_MONEY,
                ]
            ]
            .sum()
            .to_frame()
            .T
        )

        display_output[c.VAT] = display_output[c.VAT_IN_MONEY] / display_output[c.TURNOVER]
        display_output = display_output.drop(columns=[c.VAT_IN_MONEY])

        df[c.PROMO_PERCENTAGE_MARGIN] = 1 - df[c.BUYING_COST_PROMO] / (df[c.PROMO_TURNOVER] / (1 + df[c.VAT]))
        df[c.PERCENTAGE_MARGIN] = 1 - df[c.BUYING_COST_BASELINE] / (df[c.TURNOVER] / (1 + df[c.VAT]))

        display_output[c.PROMO_DEPTH] = 1 - (display_output[c.PROMO_TURNOVER] / display_output[c.PURCHASES_PROMO]) / (
            display_output[c.TURNOVER] / display_output[c.BASELINE]
        )

        df[c.UPLIFT] = df[c.PURCHASES_PROMO] / df[c.BASELINE]

        display_output = self.calculate_pv_efficiency(display_output)

        return self.format_kpi_table(display_output)

    def format_kpi_table(self, df: DataFrame) -> DataFrame:
        df = df.copy()

        def _format_value(row: Series) -> str:
            index = row[c.INDEX]
            value = row[0]
            if np.isnan(value) or value == "nan" or value == np.nan:
                return ""
            elif c.PERCENTAGE in index:
                return f"{int(value * 100)}%"
            elif (c.UPLIFT in index) or (c.PRICE in index):
                return str(np.round(value, 1))
            else:
                # comma as decimal separator
                return "{:,}".format(int(value))

        _COLUMN = "column"

        df = df[[column for column in self.COLUMN_MAP if column in df.columns]].mean().to_frame().reset_index()
        df[[c.INDEX, _COLUMN]] = df["index"].apply(lambda x: pd.Series(self.COLUMN_MAP[x]))

        df = df.pivot(index=c.INDEX, columns=_COLUMN, values=0).reset_index()
        df[c.CHANGE] = df[c.PROMO] - df[c.BASELINE]

        for column in [c.BASELINE, c.CHANGE, c.PROMO]:
            df[column] = df[[c.INDEX, column]].rename(columns={column: 0}).apply(_format_value, 1)

        df.columns.name = None

        return df[[c.INDEX, c.BASELINE, c.PROMO, c.CHANGE]]

    def create_current_data(self):
        self.current_data = self.promo_model.create_possible_prices(self.current_item_information)

        self.current_data = self.current_data.assign(
            **{
                c.START_DAY: self.get_value("start_day"),
                c.END_DAY: self.get_value("end_day"),
                c.GABLE: (
                    ("Gondelkopf" in self.get_value(c.FILIALPLAZIERUNG_INT))
                    | ("Gondelkopf-Kasse" in self.get_value(c.FILIALPLAZIERUNG_INT))
                ),
                c.TV: (is_pv_top_3 := self.get_value(c.WERBEMITTEL_NAT) == "PV_TOP_3"),
                c.PAGE_ONE: self.get_value(c.KAMPAGNE) == "SID 1",
                c.BILLBOARD: is_pv_top_3,
                c.DATE: convert_year_week_to_date(self.get_value(c.DATE)),
            }
        )

        self.current_data = self.promo_model.predict(self.current_data, predict_quantiles=True)
        self.current_data = self.calculate_financials(self.current_data)

    def calculate_financials(self, df: DataFrame) -> DataFrame:
        df[c.PROMO_PERCENTAGE_MARGIN] = 1 - df[c.PRICE_BUYING] / (df[c.PROMO_PRICE] / (1 + df[c.VAT]))
        df[c.PERCENTAGE_MARGIN] = 1 - df[c.PRICE_BUYING] / (df[c.PRICE] / (1 + df[c.VAT]))

        df[c.PROMO_MARGIN] = df[c.PURCHASES_PROMO] * df[c.PROMO_PERCENTAGE_MARGIN] * df[c.PROMO_PRICE]
        df[c.MARGIN] = df[c.BASELINE] * df[c.PERCENTAGE_MARGIN] * df[c.PRICE]

        df[c.PV] = (df[c.PRICE] - df[c.PROMO_PRICE]) * df[c.PURCHASES_PROMO]

        df[c.TURNOVER] = df[c.PRICE] * df[c.BASELINE]
        df[c.PROMO_TURNOVER] = df[c.PROMO_PRICE] * df[c.PURCHASES_PROMO]

        df[c.PROMO_PURCHASES_BY_STORE] = df[c.PURCHASES_PROMO] / self.config.constants["number_of_stores"]
        df[c.PURCHASES_BY_STORE] = df[c.BASELINE] / self.config.constants["number_of_stores"]
        df[c.REQUIRED_PALLETS_BY_WH] = np.ceil(
            (1 + self.config.constants["buffer_warehouse"])
            * df[c.PROMO_PURCHASES_BY_STORE]
            / (self.config.constants["number_of_warehouses"] * df[c.CASE_SIZE] * df[c.CASE_FACTOR])
        )

        df = self.calculate_pv_efficiency(df)

        df[c.PV] = df[c.PV].where(df[c.CATEGORY_1] != IN_OUT, 0)
        df[c.PV_EFFICIENCY_TOTAL] = df[c.PV_EFFICIENCY_TOTAL].where(df[c.CATEGORY_1] != IN_OUT, 0)
        df[c.PV_EFFICIENCY_UPLIFT] = df[c.PV_EFFICIENCY_UPLIFT].where(df[c.CATEGORY_1] != IN_OUT, 0)

        return df

    def create_options(self, options_list: list[str]) -> list[dict[str, str]]:
        return [{"label": key, "value": key} for key in options_list]

    def get_all_files(self):
        return [path.name.split(".")[0] for path in self.base_path.glob("*")]

    def save_excel(self, file_name, data: dict[str, DataFrame]) -> None:
        """
        * xlsxwriter needs to be used instead of openpyxl since openpyxl may result in broken file
        * we first save on temp path and then move it, since on databricks we will get OSerror
        if we save directly on /dbfs/
        """

        EXCEL_COLUMNS = [letter for letter in string.ascii_uppercase] + [
            first_letter + second_letter
            for first_letter in string.ascii_uppercase
            for second_letter in string.ascii_uppercase
        ]

        TEMP_PATH = "/tmp/temp.xlsx"

        with pd.ExcelWriter(
            TEMP_PATH,
            engine="xlsxwriter",
            date_format="YYYY-MM-DD",
            datetime_format="YYYY-MM-DD",
        ) as writer:
            for sheet_name, df in data.items():
                df.to_excel(writer, sheet_name=sheet_name, index=False)
                output_ws = writer.sheets[sheet_name]
                workbook = writer.book

                for column_order, column in enumerate(df.columns):
                    if "PERCENTAGE" in column:
                        format = workbook.add_format({"num_format": "0.00%"})
                    elif str(df[column].dtype) == "float64":
                        format = workbook.add_format({"num_format": "[>=100]0;[<100]0.00"})
                    else:
                        continue

                    letter = EXCEL_COLUMNS[column_order]
                    output_ws.set_column(f"{letter}2:{letter}", None, format)

        file_path = self.get_file_path(file_name)
        file_path.parent.mkdir(exist_ok=True, parents=True)
        file_path.unlink(missing_ok=True)
        copyfile(TEMP_PATH, file_path)
        Path(TEMP_PATH).unlink()

    @staticmethod
    def calculate_pv_efficiency(df):
        df["PV_EFFICIENCY_TOTAL"] = np.where(df[c.PV] != 0, -(df[c.PROMO_TURNOVER] - df[c.TURNOVER]) / df[c.PV], 0)
        df["PV_EFFICIENCY_UPLIFT"] = np.where(df[c.PV] != 0, -df[c.PROMO_TURNOVER] / df[c.PV], 0)
        return df
