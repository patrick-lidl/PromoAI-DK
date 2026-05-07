import pandas as pd
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.apt_preprocessing.apt_prep_base import AptPreProcessorBase
from promoai.constants import NON_FOOD


class ProcessApt(Pipeline):
    tables_to_save_on_snowflake = ["apt_promo_extract"]
    extra_configs_to_load = ["ItemInfo"]

    def run_content(self, item_info: DataFrame) -> dict[str, pd.DataFrame]:
        df = AptPreProcessorBase(
            country_short=self.config.country_code_iso,
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            binary_feature_conditions=self.config.binary_feature_conditions,
            filters_to_apply=self.config.filters_to_apply,
            date_input_format=self.config.date_input_format,
            assign_pseudo_item_number=self.config.get("assign_pseudo_item_number", False),
        ).apt_promoai_pd

        df = df.drop(columns=["Listungsart", "AKTIONS_CATEGORY"])

        df = self.add_item_info(df, item_info)
        df = self.fill_missing_vat_with_defaults(df)

        return {"apt_promo_extract": df}

    def fill_missing_vat_with_defaults(self, df: DataFrame) -> DataFrame:
        """Fill missing VAT with configured defaults based on category and date."""
        if not df[c.VAT].isna().any():
            return df

        default_vat_config = self.config.default_vat

        for period in default_vat_config["non_food"]:
            end_date = pd.to_datetime(period["end_date"])
            vat_rate = period["vat"]
            is_non_food = df[c.CATEGORY_1] == NON_FOOD
            in_period = df[c.DATE] <= end_date
            df.loc[df[c.VAT].isna() & is_non_food & in_period, c.VAT] = vat_rate

        for period in default_vat_config["food"]:
            end_date = pd.to_datetime(period["end_date"])
            vat_rate = period["vat"]
            is_food = df[c.CATEGORY_1] != NON_FOOD
            in_period = df[c.DATE] <= end_date
            df.loc[df[c.VAT].isna() & is_food & in_period, c.VAT] = vat_rate

        return df

    def add_item_info(self, df: DataFrame, item_info: DataFrame) -> DataFrame:
        df = df.merge(
            item_info[
                [
                    c.SRC_ORIG_ITEM_NR,
                    c.ITEM_SHORT_DESCRIPTION,
                    c.CATEGORY_1,
                    c.CATEGORY_2,
                    c.ITEM_GROUP,
                    c.VAT,
                    c.DAT_REC_START,
                    c.DAT_REC_END,
                ]
            ],
            how="left",
        )

        mask = ((df["DATE"] >= df[c.DAT_REC_START]) & (df["DATE"] <= df[c.DAT_REC_END])) | df[c.DAT_REC_START].isna()
        mask |= df[c.SRC_ORIG_ITEM_NR].str.contains("new")
        return df[mask].drop(columns=[c.DAT_REC_START, c.DAT_REC_END])
