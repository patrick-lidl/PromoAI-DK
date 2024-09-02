import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from infrastructure_api.cache_manager import cache
from infrastructure_api.config_manager import Config
from pandas.core.api import DataFrame

import promoai.utils.columns as c
from promoai.utils.misc import (
    change_day_to_monday,
    full_union,
    get_child_subsidy_week,
    get_salary_week,
    make_weekly,
)

warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)
warnings.simplefilter(action="ignore", category=UserWarning)


class NeuralWrapper:
    PROPHET_DATE = "ds"
    PROPHET_ID = c.ID
    PROPHET_TARGET = "y"

    def __init__(
        self,
        neural_prophet_kwargs: Config,
        value_column: str,
        id_column: str,
        add_salary_week: bool,
        date_column: str,
        frequency: str,
        ids_with_average: Optional[List[str]] = None,
    ):
        self.neural_prophet_kwargs = neural_prophet_kwargs
        self.value_column = value_column
        self.id_column = id_column
        self.add_salary_week = add_salary_week
        self.date_column = date_column
        self.frequency = frequency
        self.ids_with_average = ids_with_average or []

    def _prepare_data(self, df: DataFrame) -> DataFrame:
        """Formats data before running neural prophet to standardized input, see run_neural_prophet"""

        df = pd.DataFrame(
            data=df[[self.date_column, self.id_column, self.value_column]].values,
            columns=[self.PROPHET_DATE, self.PROPHET_ID, self.PROPHET_TARGET],
        )

        df[self.PROPHET_TARGET] = df[self.PROPHET_TARGET].astype(float)
        df[self.PROPHET_ID] = df[self.PROPHET_ID].astype(str)

        return df

    def adjust_kwargs(self, df: DataFrame) -> None:
        if df[c.ID].nunique() == 1:
            self.neural_prophet_kwargs["trend_global_local"] = "global"
            self.neural_prophet_kwargs["season_global_local"] = "global"

        if df[self.PROPHET_DATE].nunique() < 104:
            self.neural_prophet_kwargs["growth"] = "off"
            self.neural_prophet_kwargs["trend_global_local"] = "global"

    def create_average_model(self, df: DataFrame) -> None:
        self.average_model = (
            df[df[self.date_column] > df[self.date_column].max() - pd.Timedelta(weeks=8)][
                [self.date_column, self.id_column, self.value_column]
            ]
            .sort_values([self.id_column, self.date_column])
            .groupby(self.id_column)[self.value_column]
            .mean()
            .reset_index()
            .rename(columns={self.value_column: c.VALUE})
            .assign(
                **{
                    c.VARIABLE: self.value_column,
                    c.SOURCE: "AUTOMATED_AVERAGE",
                }
            )
        )

    def train(self, df: DataFrame) -> None:
        """Train neural prophet model and return the model
        TEMPORARY passing neural_prophet_kwargs to cache"""
        from neuralprophet import NeuralProphet, set_log_level

        set_log_level("ERROR")

        df, data_for_average = self.split_data_for_average(df)
        self.create_average_model(data_for_average)

        df = self._prepare_data(df)

        self.adjust_kwargs(df)
        self.model = NeuralProphet(**self.neural_prophet_kwargs, drop_missing=True)

        if self.add_salary_week:
            self.add_salary_week_data(df)
            self.model.add_future_regressor("CHILD_SUBSIDY", mode="multiplicative")
            self.model.add_future_regressor(c.SALARY_WEEK, mode="multiplicative")

        self.train_data = df
        self.last_date = df[self.PROPHET_DATE].max()
        self.model.fit(df, freq=self.frequency, minimal=True, progress=False)

    def split_data_for_average(self, df: DataFrame) -> Tuple[DataFrame, DataFrame]:
        observations_by_id = df.groupby(self.id_column).transform("size")
        average_condition = (
            observations_by_id < self.neural_prophet_kwargs.n_lags + self.neural_prophet_kwargs.n_forecasts
        ) | df[self.id_column].isin(self.ids_with_average)
        return df[~average_condition], df[average_condition]

    def predict(
        self,
        steps_to_predict: int,
        clip_lower: Optional[int] = 0,
        round_to_integer: bool = True,
    ) -> tuple[DataFrame, DataFrame]:
        df = self.train_data.copy()

        for _ in range(int(np.ceil(steps_to_predict / self.neural_prophet_kwargs.n_forecasts))):
            out = self.create_data_to_predict(df, steps_to_predict=self.neural_prophet_kwargs.n_forecasts)

            if self.add_salary_week:
                self.add_salary_week_data(df)
                self.add_salary_week_data(out)

                regressors_df = out[[self.PROPHET_DATE, c.SALARY_WEEK, "CHILD_SUBSIDY"]].drop_duplicates()
            else:
                regressors_df = None

            future = self.model.make_future_dataframe(
                df[self.train_data.columns],
                regressors_df=regressors_df,
                periods=self.neural_prophet_kwargs.n_forecasts,
                n_historic_predictions=False,
            )

            if self.add_salary_week:
                # TODO shouldn't be necessary here
                self.add_salary_week_data(future)
            out = self.model.predict(future)

            out[self.PROPHET_TARGET] = (
                out[
                    [self.PROPHET_TARGET]
                    + [column for column in out.columns if ("yhat" in str(column)) and ("%" not in str(column))]
                ]
                .bfill(axis=1)
                .iloc[:, 0]
            )
            out["ar"] = out[[column for column in out.columns if str(column).startswith("ar")]].sum(axis=1)

            out = out[
                [self.PROPHET_DATE, self.PROPHET_ID, self.PROPHET_TARGET, "ar"]
                + [
                    column
                    for column in out.columns
                    if str(column).startswith(("season", "trend", "future_regressors_multiplicative"))
                ]
            ]

            if clip_lower is not None:
                out[self.PROPHET_TARGET] = out[self.PROPHET_TARGET].clip(lower=clip_lower)

            out = out[out[self.PROPHET_DATE] > df[self.PROPHET_DATE].max()]
            df = pd.concat([df, out])

        df = df.rename(
            columns={
                self.PROPHET_DATE: self.date_column,
                self.PROPHET_ID: self.id_column,
                self.PROPHET_TARGET: self.value_column,
            }
        )

        if round_to_integer:
            df[self.value_column] = df[self.value_column].round(0)

        explained = df.melt(id_vars=[self.date_column, self.id_column])

        if not self.average_model.empty:
            df = pd.concat(
                [
                    df,
                    full_union(
                        self.average_model.rename(columns={c.VALUE: self.value_column})[
                            [self.id_column, self.value_column]
                        ],
                        df[[c.DATE]].drop_duplicates(),
                    ),
                ]
            )

        return df[[self.date_column, self.id_column, self.value_column]], explained

    def add_salary_week_data(self, df: DataFrame) -> None:
        df[c.SALARY_WEEK] = get_salary_week(df[self.PROPHET_DATE])
        df["CHILD_SUBSIDY"] = get_child_subsidy_week(df[self.PROPHET_DATE])

    def create_data_to_predict(self, df: DataFrame, steps_to_predict: int) -> DataFrame:
        if self.frequency == "W-MON":
            future_dates = [df["ds"].max() + pd.Timedelta(days=7 * week) for week in range(1, (steps_to_predict + 1))]
        elif self.frequency == "D":
            if steps_to_predict % 7 != 0:
                raise ValueError("Daily steps to predict need to be full week")
            future_dates = [df["ds"].max() + pd.Timedelta(days=day) for day in range(1, (steps_to_predict + 1))]

        elif self.frequency == "MS":
            future_dates = [
                df["ds"].max() + pd.Timedelta(days=28 * month) for month in range(1, (steps_to_predict + 1))
            ]
            future_dates = [pd.to_datetime(date.strftime("%Y-%m-01")) for date in future_dates]
            future_dates = list(set(future_dates))
        else:
            raise NotImplementedError

        return full_union(
            pd.DataFrame(data=future_dates, columns=[self.PROPHET_DATE]).sort_values(self.PROPHET_DATE),
            df[[c.ID]].drop_duplicates(),
        )

    def scale_daily_to_weekly(self, weekly: DataFrame, daily: DataFrame) -> DataFrame:
        daily["MONDAY"] = change_day_to_monday(daily[self.date_column])
        daily["TOTAL_SUM"] = daily.groupby(["MONDAY", self.id_column])[self.value_column].transform("sum")
        daily = daily.merge(
            weekly[[self.date_column, self.id_column, self.value_column]].rename(
                columns={self.value_column: "VALUE_WEEKLY", self.date_column: "MONDAY"}
            ),
            how="left",
        )
        daily[self.value_column] *= np.where(
            (daily["VALUE_WEEKLY"] > 0) * (daily["TOTAL_SUM"] > 0),
            daily["VALUE_WEEKLY"] / daily["TOTAL_SUM"],
            0,
        )
        daily = daily.drop(columns=["TOTAL_SUM", "MONDAY", "VALUE_WEEKLY"])
        return daily


@cache
def run_neural_prophet_monthly(
    df: DataFrame,
    steps_to_predict: int,
    neural_prophet_kwargs: Config,
    value_column: str,
    id_column: str,
    date_column: str = c.DATE,
) -> tuple[DataFrame, DataFrame]:
    model = NeuralWrapper(
        neural_prophet_kwargs=neural_prophet_kwargs,
        value_column=value_column,
        id_column=id_column,
        add_salary_week=False,
        date_column=date_column,
        frequency="MS",
    )
    model.train(df)
    return model.predict(steps_to_predict)


@cache
def run_neural_prophet_weekly(
    df: DataFrame,
    steps_to_predict: int,
    neural_prophet_kwargs: Config,
    value_column: str,
    id_column: str,
    add_salary_week: bool = True,
    date_column: str = c.DATE,
    ids_with_average: Optional[List[str]] = None,
    round_to_integer: bool = True,
) -> tuple[DataFrame, DataFrame]:
    model = NeuralWrapper(
        neural_prophet_kwargs=neural_prophet_kwargs,
        value_column=value_column,
        id_column=id_column,
        add_salary_week=add_salary_week,
        date_column=date_column,
        frequency="W-MON",
        ids_with_average=ids_with_average,
    )
    model.train(df)
    return model.predict(steps_to_predict, round_to_integer=round_to_integer)


@cache
def run_neural_prophet_daily(
    daily: DataFrame,
    steps_to_predict: int,
    neural_prophet_kwargs_daily: Config,
    neural_prophet_kwargs_weekly: Config,
    value_column: str,
    id_column: str,
    add_salary_week: bool = True,
    date_column: str = c.DATE,
    ids_with_average: Optional[List[str]] = None,
) -> DataFrame:
    weekly = make_weekly(daily, [id_column], [value_column])

    weekly_model = NeuralWrapper(
        neural_prophet_kwargs=neural_prophet_kwargs_weekly,
        value_column=value_column,
        id_column=id_column,
        add_salary_week=add_salary_week,
        date_column=date_column,
        frequency="W-MON",
        ids_with_average=ids_with_average,
    )
    daily_model = NeuralWrapper(
        neural_prophet_kwargs=neural_prophet_kwargs_daily,
        value_column=value_column,
        id_column=id_column,
        # TODO: salary week doesn't work for daily model
        add_salary_week=False,
        date_column=date_column,
        frequency="D",
        ids_with_average=ids_with_average,
    )
    weekly_model.train(weekly)
    daily_model.train(daily)

    predictions_weekly, _ = weekly_model.predict(steps_to_predict)
    predictions, _ = daily_model.predict(steps_to_predict * 7)
    predictions = daily_model.scale_daily_to_weekly(predictions_weekly, predictions)
    return predictions
