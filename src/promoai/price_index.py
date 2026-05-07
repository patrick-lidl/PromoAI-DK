import datetime

import numpy as np
import pandas as pd
import requests  # type: ignore
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import promoai.columns as c


class PriceIndex(Pipeline):
    no_cache = True

    WEEKS_IN_YEAR = 52

    def run_content(self) -> dict[str, DataFrame]:
        inflation = self.get_inflation(
            country_code=self.config["country_code_iso"],
            coicop=self.config.coicop,
            baseline_year=self.config["inflation_baseline_year"],
        )

        start_date = pd.to_datetime(
            self.data_manager._snowflake_manager.snowflake_kwargs["common"]["first_date_in_scope"]
        )
        end_date = self.train_date + pd.Timedelta(weeks=self.config.timesteps_to_predict)

        inflation = inflation.rename(columns={"INDEX": c.PRICE_INDEX})

        price_index = pd.DataFrame(pd.date_range(start_date, end_date, freq="W-MON"), columns=[c.DATE])
        price_index[c.YEAR] = price_index[c.DATE].dt.strftime("%Y")
        price_index[c.MONTH] = price_index[c.DATE].dt.strftime("%m")
        price_index = price_index.merge(inflation, how="left", on=[c.YEAR, c.MONTH])

        assumed_weekly_inflation = np.log(self.config.assumed_inflation ** (1 / self.WEEKS_IN_YEAR))

        price_index[c.PRICE_INDEX] = np.log(price_index[c.PRICE_INDEX])
        price_index_increase = np.where(price_index[c.PRICE_INDEX].isna(), assumed_weekly_inflation, 0)
        price_index[c.PRICE_INDEX] = price_index[c.PRICE_INDEX].fillna(
            price_index[c.PRICE_INDEX].ffill() + price_index_increase.cumsum()
        )

        price_index[c.PRICE_INDEX] = np.exp(
            price_index[c.PRICE_INDEX] - float(price_index.loc[0, c.PRICE_INDEX])  # type: ignore[arg-type]
        )

        return {"price_index": price_index[[c.DATE, c.PRICE_INDEX]]}

    @staticmethod
    def _verify_country_code(api_base_uri, coicop, dataset_code, country_code):
        """Verifies that specified country_code is available in eurostat statistics API."""
        curr_year = datetime.datetime.now().year
        query_url = (
            f"{api_base_uri}/statistics/1.0/data/{dataset_code}?format=JSON&lang=EN"
            f"&sinceTimePeriod={curr_year}&freq=M&coicop={coicop}"
        )
        response = requests.get(query_url, verify=False)
        response.raise_for_status()  # Raise an exception for 4xx or 5xx status codes
        geo_data = response.json()
        country_codes = geo_data["dimension"]["geo"]["category"]["label"]
        if country_code not in country_codes:
            raise ValueError(
                f"Country not found in the Eurostat database. Available country codes are: {country_codes}"
            )

    @staticmethod
    def _query_eurostat(
        api_base_uri: str, coicop: str, dataset_code: str, baseline_code: str, country_code, start_year
    ) -> pd.DataFrame:
        """Executes http post request to eurostat statistics API."""
        # Build URL using the "Statistics" API from Eurostat
        query_url = (
            f"{api_base_uri}/statistics/1.0/data/{dataset_code}?format=JSON&lang=EN"
            f"&sinceTimePeriod={start_year}&geo={country_code}&unit={baseline_code}&freq=M&coicop={coicop}"
        )
        # Make the request to the Eurostat API
        response = requests.get(query_url, verify=False)
        if response.status_code != 200:
            raise Exception(f"Could not get inflation data from Eurostat API (Status code = {response.status_code}")
        data = response.json()
        if len(data["value"]) == 0:
            raise Exception(
                "Inflation data returned by Eurostat API is empty. Please check your filters.  E.g. try to use a later"
                "index baseline such as 2005. Also note that for some countries, not all coicop indices are available."
            )
        cpi_df = PriceIndex.build_cpi_df(data)
        return cpi_df

    @staticmethod
    def build_cpi_df(data: dict) -> pd.DataFrame:
        """
        Builds Consumer Price Index DataFrame
        Args:
            data: the data

        Returns:
        A DataFrame with Date and Index (CPI) column
        """
        dates = list(data["dimension"]["time"]["category"]["label"].values())
        index_val = list(data["value"].values())
        # align column length (at start of month, the API returns the new month although no index val is available)
        if len(dates) != len(index_val):
            min_length = min(len(dates), len(index_val))
            dates = dates[:min_length]
            index_val = index_val[:min_length]
        cpi_df = pd.DataFrame.from_dict(
            {
                "Date": dates,
                "INDEX": index_val,
            }
        )
        return cpi_df

    @staticmethod
    def _get_baseline_code(year: int) -> str:
        codes = {1996: "I96", 2005: "I05", 2015: "I15"}
        try:
            return codes[year]
        except KeyError:
            raise ValueError(
                f"Baseline year must be one of the following:{tuple(codes.keys())}. Provided year: {year}."
            )

    @staticmethod
    def get_inflation(
        country_code: str, coicop: str, start_year: int = 2015, baseline_year: int = 1996
    ) -> pd.DataFrame:
        """
        Queries the Consumer Price Index (CPI) from Eurostat Statistics API for a specified European country and time.

        Parameters:
        country_code (str): The code of the country to get data for (e.g., 'DE', 'SE', 'CZ').
        coicop (str): The code classifying which products are part price index
        (Classification of individual consumption by purpose. E.g., 'FOOD' or 'CP00')
        start_year (int): The year when the data should start (e.g., 2020).
        baseline_year (int): The reference year that sets the Consumer Price Index to 100 as baseline value. Must be
        1996, 2005, or 2015.

        Returns:
        pd.DataFrame: DataFrame containing the monthly CPI data for the specified country and start year until now.
        """
        # Eurostat API endpoint for HICP (Harmonized Index of Consumer Prices)
        API_BASE_URI = "https://ec.europa.eu/eurostat/api/dissemination"
        DATASET_CODE = "prc_hicp_midx"

        # makes sure that specified country_code is available in eurostat API
        PriceIndex._verify_country_code(API_BASE_URI, coicop, DATASET_CODE, country_code)

        # get code representing the year when the index is set to 100
        baseline_code = PriceIndex._get_baseline_code(baseline_year)

        # make request to eurostat api
        cpi_df = PriceIndex._query_eurostat(API_BASE_URI, coicop, DATASET_CODE, baseline_code, country_code, start_year)

        # adjust structure of DF to the required format: YEAR_MONTH, INDEX, YEAR, MONTH
        cpi_df["YEAR"] = cpi_df["Date"].str[:4]
        cpi_df["MONTH"] = cpi_df["Date"].str[5:]
        cpi_df["YEAR_MONTH"] = cpi_df["YEAR"] + "M" + cpi_df["MONTH"]
        cpi_df = cpi_df.loc[:, ["YEAR_MONTH", "INDEX", "YEAR", "MONTH"]]

        return cpi_df
