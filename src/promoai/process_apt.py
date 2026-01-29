import pandas as pd
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.apt_preprocessing.apt_prep_base import AptPreProcessorBase


class ProcessApt(Pipeline):
    tables_to_save_on_snowflake = ["apt_promo_extract"]

    def run_content(self, item_info: DataFrame) -> dict[str, pd.DataFrame]:
        df = AptPreProcessorBase(
            country_short=self.config.country_code_iso,
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            binary_feature_conditions=self.config.binary_feature_conditions,
            filters_to_apply=self.config.filters_to_apply,
            date_input_format=self.config.date_input_format,
            assign_pseudo_item_number=self.config.get("assign_pseudo_item_number", False),
            pw_start_dict=self.config.get("promo_week_start", None),
            # limit_promo_days=self.config.get("limit_promo_days", None),
        ).apt_promoai_pd

        df = df.drop(columns=["Listungsart", "AKTIONS_CATEGORY"])

        df = self.add_item_info(df, item_info)

        df[c.VAT] = df[c.VAT].fillna(self.config.default_vat)

        return {"apt_promo_extract": df}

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
