import io
import logging
from typing import Protocol

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pandas.api.types import is_categorical_dtype  # type: ignore
from pandas.core.api import DataFrame
from PIL import Image

import promoai.columns as c
from promoai.constants import ASSORTMENT, IN_OUT, LIDL_PLUS, NORMAL


class PlotCallback(Protocol):
    def __call__(self, df: DataFrame, ax: Axes) -> Axes: ...


class AxesCallback(Protocol):
    def __call__(self, ax: Axes, title: str, is_last_row: bool, is_last_col: bool) -> None: ...


def log_model_results(df_eval: DataFrame) -> None:
    """Wrapper around ModelEvaluation(df=df_eval).run()."""
    if not isinstance(df_eval, DataFrame):
        logging.warning("Logging model results only works, if return is of type DataFrame")
        return df_eval

    try:
        ModelEvaluation(df=df_eval).run()
    except Exception as e:
        logging.error(f"Writing evaluation to mlflow failed with error: {e}")


def log_to_mlflow(key: str):
    """
    If there is an active run, logs output of wrapped function to mlflow, using the provided key.
    """

    def decorator(func):
        def wrapper(*args, **kwargs):
            result = func(*args, **kwargs)

            active_run = mlflow.active_run()
            if not active_run:
                return result

            if isinstance(result, (int, float, str)):
                mlflow.log_metric(key, result)
            elif isinstance(result, DataFrame):
                csv_buffer = io.StringIO()
                result.to_csv(csv_buffer, index=False)
                mlflow.log_text(csv_buffer.getvalue(), key + ".csv")
            elif isinstance(result, Figure):
                img_buffer = io.BytesIO()
                result.savefig(img_buffer, format="png")
                img_buffer.seek(0)
                mlflow.log_image(Image.open(img_buffer), key + ".png")
            else:
                # no other types implemented yet, feel free to add more
                logging.info("No fitting type to log")
                pass
            return result

        return wrapper

    return decorator


class ModelEvaluation:
    _APT = "APT"
    _PROMOAI = "PROMOAI"

    _APE_PROMOAI = "APE_PROMOAI"
    _PE_PROMOAI = "PE_PROMOAI"

    _APE_APT = "APE_APT"
    _PE_APT = "PE_APT"

    def __init__(self, df: DataFrame, training_cutoff: int | None = 12) -> None:
        self._df = df
        # Should be in sync with the forecasting horizon the model is used for
        # Since the purchasing department plans ~12 weeks into the future,
        # it currently defaults to 12
        self._training_cutoff = training_cutoff

    @property
    def df_eval(self) -> DataFrame:
        cutoff_query = f"WEEK_SINCE_TRAINING <= {self._training_cutoff}" if self._training_cutoff else "index == index"
        prognosis_query = f"{c.APT_PROGNOSIS} > 0"  # values of zero indicate a missing entry in APT
        category_query = f"{c.CATEGORY_2} != 'Verkauf, Artikel nicht in WaWi angelegt'"

        df = (
            self._df.query(
                f"({cutoff_query}) and ({prognosis_query}) and {category_query}"
            ).copy()  # avoid updates on slice of df
        )

        # use categorical column for easier handling in plots, like sorting
        df[c.CATEGORY_1] = pd.Categorical(
            df[c.CATEGORY_1], categories=df[c.CATEGORY_1].sort_values().unique(), ordered=True
        )
        df[c.CATEGORY_2] = pd.Categorical(
            df[c.CATEGORY_2], categories=df[c.CATEGORY_2].sort_values().unique(), ordered=True
        )

        # Explicitly sort, so (1) Normal (2) LIDL PLUS
        # extend if required
        df[c.CAMPAIGN_TYPE] = pd.Categorical(df[c.CAMPAIGN_TYPE], categories=[NORMAL, LIDL_PLUS], ordered=True)

        df = df.sort_values([c.CATEGORY_1, c.CATEGORY_2, c.CAMPAIGN_TYPE])

        df[self._APE_PROMOAI] = np.abs((df[c.PROMOAI_PROGNOSIS] - df[c.PURCHASES_PROMO]) / df[c.PURCHASES_PROMO]) * 100
        df[self._PE_PROMOAI] = ((df[c.PROMOAI_PROGNOSIS] - df[c.PURCHASES_PROMO]) / df[c.PURCHASES_PROMO]) * 100

        df[self._APE_APT] = np.abs((df[c.APT_PROGNOSIS] - df[c.PURCHASES_PROMO]) / df[c.PURCHASES_PROMO]) * 100
        df[self._PE_APT] = ((df[c.APT_PROGNOSIS] - df[c.PURCHASES_PROMO]) / df[c.PURCHASES_PROMO]) * 100

        return df

    @property
    def df_potential_purchases(self) -> DataFrame:
        return (
            self.df_eval
            # the model is not trained on the actual purchases but rather the potential purchases,
            # adjusted for OOS situation in stores, therefore the evaluation of the model
            # should not be on the actual but also the potential purchases
            .query("COMPARISON_VARIABLE == 'POTENTIAL_PURCHASES'")
        )

    @property
    def df_actual_purchases(self) -> DataFrame:
        return self.df_eval.query("COMPARISON_VARIABLE == 'PURCHASES'")

    @property
    def color_pallets(self) -> dict[str, dict[str, str]]:
        """The downside of explicitly defining the color pallet is an error for new values.

        However, I want to explicitly control the color mapping, therefore keep it like this.
        """
        return {
            "CAMPAIGN_TYPE": {
                NORMAL: "#015AA2",
                LIDL_PLUS: "#EE1C25",
            },
            "PROGNOSIS_TYPE": {
                self._APT: "#015AA2",
                self._PROMOAI: "#EE1C25",
            },
        }

    @log_to_mlflow("ape_boxplot_by_category_1")
    def _ape_boxplot_by_category(self) -> Figure:
        import seaborn as sns

        def fn_plot(df: DataFrame, ax: Axes, *args, **kwargs) -> Axes:
            return sns.boxplot(
                ax=ax,
                x=c.CATEGORY_2,
                y=self._APE_PROMOAI,
                hue=c.CAMPAIGN_TYPE,
                data=df,
                palette=self.color_pallets.get("CAMPAIGN_TYPE"),
                showfliers=False,
                width=0.6,
            )

        def fn_axes(ax: Axes, title, *args, **kwargs) -> None:
            ax.set_title(title)
            ax.set_ylabel("Absolute Percentage Error (in %)")
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelrotation=-45)  # avoid overlap for long string
            ax.legend(title=c.CAMPAIGN_TYPE)

        return self._create_grid_plots(
            df=self.df_potential_purchases,
            dim1=c.CATEGORY_1,
            dim2=None,
            fn_plot=fn_plot,
            fn_axes=fn_axes,
            subplots_kws={"sharex": True},
            show_x_labels=True,
        )

    def _ape_boxplot_by_prognosis_type(self) -> None:
        import seaborn as sns

        _PROGNOSIS_TYPE = "PROGNOSIS_TYPE"
        _APE = "APE"

        def melt_df(df: DataFrame) -> DataFrame:
            df = df.melt(
                id_vars=[c.DATE, c.TRAIN_DATE, c.SRC_ORIG_ITEM_NR, c.CAMPAIGN_TYPE, c.CATEGORY_1, c.CATEGORY_2],
                value_vars=[self._APE_PROMOAI, self._APE_APT],
                var_name=_PROGNOSIS_TYPE,
                value_name=_APE,
            )

            df[_PROGNOSIS_TYPE] = np.select(
                [df[_PROGNOSIS_TYPE] == self._APE_PROMOAI, df[_PROGNOSIS_TYPE] == self._APE_APT],
                [self._PROMOAI, self._APT],
            )

            return df

        def fn_plot(df: DataFrame, ax: Axes, *args, **kwargs) -> Axes:
            return sns.boxplot(
                data=df,
                ax=ax,
                x=c.CATEGORY_2,
                y=_APE,
                hue=_PROGNOSIS_TYPE,
                palette=self.color_pallets.get("PROGNOSIS_TYPE"),
                showfliers=False,
                width=0.6,
            )

        def fn_axes(ax: Axes, title: str, *args, **kwargs):
            ax.set_title(title)
            ax.set_ylabel("Absolute Percentage Error (in %)")
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelrotation=-45)
            ax.legend(title="PROGNOSIS TYPE")

        @log_to_mlflow("ape_boxplot_by_prognosis_type_potential_purchases")
        def potential_purchases():
            return self._create_grid_plots(
                df=melt_df(self.df_potential_purchases),
                dim1=c.CATEGORY_1,
                dim2=c.CAMPAIGN_TYPE,
                fn_plot=fn_plot,
                fn_axes=fn_axes,
                subplots_kws={"sharex": True},
                show_x_labels=True,
            )

        @log_to_mlflow("ape_boxplot_by_prognosis_type_purchases")
        def purchases():
            return self._create_grid_plots(
                df=melt_df(self.df_actual_purchases),
                dim1=c.CATEGORY_1,
                dim2=c.CAMPAIGN_TYPE,
                fn_plot=fn_plot,
                fn_axes=fn_axes,
                subplots_kws={"sharex": True},
                show_x_labels=True,
            )

        potential_purchases()
        purchases()

    @log_to_mlflow("model_bias_per_category_1")
    def _model_bias_by_category(self) -> Figure:
        import seaborn as sns

        def fn_plot(df: DataFrame, ax: Axes, *args, **kwargs) -> Axes:
            _BINS = np.linspace(-100, 500, 100)

            return sns.histplot(
                data=df,
                x=self._PE_PROMOAI,
                kde=True,
                bins=_BINS,
                line_kws={"color": "r", "linewidth": 1, "linestyle": "-"},
                ax=ax,
            )

        def fn_axes(ax: Axes, title: str, *args, **kwargs) -> None:
            ax.set_title(title)
            ax.set_xlabel("Percentage Error (in %)")
            ax.set_ylabel("")
            ax.set_xlim((-100, 500))

        return self._create_grid_plots(
            df=self.df_potential_purchases,
            dim1=c.CATEGORY_1,
            dim2=c.CAMPAIGN_TYPE,
            fn_plot=fn_plot,
            fn_axes=fn_axes,
            show_x_labels=True,
        )

    @log_to_mlflow("error_per_model")
    def _error_per_model(self) -> DataFrame:
        _DIMENSIONS = [c.TRAIN_DATE, c.WEEK_SINCE_TRAINING, c.CATEGORY_1, c.CAMPAIGN_TYPE]

        return self._model_error(self.df_potential_purchases, _DIMENSIONS).sort_values(
            _DIMENSIONS, ascending=[False, True, True, True]
        )

    def _error_over_time(self) -> None:
        _DIMENSIONS = [c.TRAIN_DATE, c.WEEK_SINCE_TRAINING, c.CAMPAIGN_TYPE, c.CATEGORY_2]

        @log_to_mlflow("error_over_time_assortment")
        def assortment() -> Figure:
            df = self.df_potential_purchases.query(f"{c.CATEGORY_1} == '{ASSORTMENT}'")
            df = self._model_error(df, _DIMENSIONS).sort_values(_DIMENSIONS, ascending=[False, True, True, True])

            return self._error_over_time_by_category_2(
                df,
                pallete=self.color_pallets.get("CAMPAIGN_TYPE"),
            )

        @log_to_mlflow("error_over_time_inout")
        def in_out() -> Figure:
            df = self.df_potential_purchases.query(f"{c.CATEGORY_1} == '{IN_OUT}'")
            df = self._model_error(df, _DIMENSIONS).sort_values(_DIMENSIONS, ascending=[False, True, True, True])

            return self._error_over_time_by_category_2(
                df,
                pallete=self.color_pallets.get("CAMPAIGN_TYPE"),
            )

        assortment()
        in_out()

    @staticmethod
    def _model_error(
        df: DataFrame,
        dimensions: list[str] | None = None,
        filter_empty: bool = True,
    ):
        return (
            df.groupby(dimensions, as_index=False)
            .apply(
                lambda x: pd.Series(
                    {
                        "MAPE": np.mean(
                            np.abs((x[c.PROMOAI_PROGNOSIS] - x[c.PURCHASES_PROMO]) / x[c.PURCHASES_PROMO])
                        ).round(4),
                        "WMAPE": (
                            np.sum(np.abs(x[c.PROMOAI_PROGNOSIS] - x[c.PURCHASES_PROMO])) / np.sum(x[c.PURCHASES_PROMO])
                        ).round(4),
                        "MDAPE": np.median(
                            np.abs((x[c.PROMOAI_PROGNOSIS] - x[c.PURCHASES_PROMO]) / x[c.PURCHASES_PROMO])
                        ).round(4),
                        "N_OBS": x.shape[0],
                    }
                ),
                include_groups=False,  # type: ignore[call-overload]
            )
            .query(
                "N_OBS > 0" if filter_empty else "index == index"
            )  # table will be expanded for all combinations of categorical column combinations
        )

    @staticmethod
    def _error_over_time_by_category_2(
        df: DataFrame, error_metric: str = "MDAPE", pallete: dict | list | None = None
    ) -> Figure:
        import seaborn as sns

        def fn_plot(df: DataFrame, ax: Axes, *args, **kwargs) -> Axes:
            return sns.lineplot(
                data=df,
                x=c.WEEK_SINCE_TRAINING,
                y=error_metric,
                hue=c.CAMPAIGN_TYPE,
                ax=ax,
                markers=True,
                palette=pallete,
            )

        def fn_axes(ax: Axes, title: str, is_last_row: bool, *args, **kwargs) -> None:
            ax.set_title(title)
            if is_last_row:
                ax.set_xlabel("Weeks since training")
            else:
                ax.set_xlabel("")

            ax.set_ylabel("Median Absolute Percentage Error")
            ax.set_ylim(0, 2)  # keep error on same scale, PE above 200% have to be checked anyway

        return ModelEvaluation._create_grid_plots(
            df=df,
            dim1=c.TRAIN_DATE,
            dim2=c.CATEGORY_2,
            fn_plot=fn_plot,
            fn_axes=fn_axes,
            col_length=8,
            row_length=3,
            subplots_kws={"sharey": True},
            show_x_labels=False,
        )

    @staticmethod
    def _create_grid_plots(
        df: DataFrame,
        dim1: str,
        dim2: str | None,
        fn_plot: PlotCallback,
        fn_axes: AxesCallback,
        col_length: int = 8,
        row_length: int = 6,
        subplots_kws: dict | None = None,
        show_x_labels: bool = False,
    ) -> Figure:
        """Creates a grid of plots.

        Given the provided DataFrame, for each unique value in dim1 and dim2 columns,
        a row / column of plots with the respective filtered data is added to the figure.
        """

        _DUMMY_COL = "DUMMY_COL"

        if subplots_kws is None:
            subplots_kws = {}

        if dim2 is None:
            dim2 = _DUMMY_COL
            # Add dummy column with one unique entry
            if _DUMMY_COL in df.columns:
                raise ValueError(f"{_DUMMY_COL} already exists in df")
            df = df.copy()  # do not modify original df
            df[_DUMMY_COL] = pd.Categorical(np.repeat(1, df.shape[0]), categories=[1])

        unique_dim1 = (
            df[dim1].cat.categories.to_list()
            if is_categorical_dtype(df[dim1].dtype)
            else df[dim1].sort_values().unique().tolist()
        )
        num_dim1 = len(unique_dim1)

        unique_dim2 = (
            df[dim2].cat.categories.to_list()
            if is_categorical_dtype(df[dim2].dtype)
            else df[dim2].sort_values().unique().tolist()
        )
        num_dim2 = len(unique_dim2)

        fig, axes = plt.subplots(
            num_dim1,
            num_dim2,
            figsize=(col_length * num_dim2, row_length * num_dim1),
            **subplots_kws,
        )

        # add dimensions to also work for 1 unique value
        if num_dim2 == 1 and num_dim1 == 1:
            axes = np.array([[axes]])
        elif num_dim1 == 1:
            axes = axes[np.newaxis, :]
        elif num_dim2 == 1:
            axes = axes[:, np.newaxis]

        for i, dim1_value in enumerate(unique_dim1):
            for j, dim2_value in enumerate(unique_dim2):
                ax = axes[i][j]
                df_filtered = df[(df[dim1] == dim1_value) & (df[dim2] == dim2_value)]
                fn_plot(df=df_filtered, ax=ax)
                fn_axes(
                    ax=ax,
                    title=f"{dim1_value} | {dim2_value}" if dim2 != _DUMMY_COL else dim1_value,
                    is_last_row=i == num_dim1 - 1,
                    is_last_col=j == num_dim2 - 1,
                )

                if show_x_labels:
                    ax.tick_params(labelbottom=True)

        fig.tight_layout()

        return fig

    def run(self) -> None:
        """Runs all required methods within the class.

        To add a new artifact to the mlflow logging process,
        just add the method here and wrap it with the 'log_to_mlflow' decorator
        """

        self._ape_boxplot_by_category()
        self._model_bias_by_category()
        self._error_per_model()
        self._error_over_time()
        self._ape_boxplot_by_prognosis_type()
