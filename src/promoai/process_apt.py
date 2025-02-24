import pandas as pd
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame

import promoai.columns as c
from promoai.apt_preprocessing.apt_prep_base import AptPreProcessorBase


class ProcessApt(Pipeline):
    tables_to_save_on_snowflake = ["apt_promo_extract"]

    def run_content(self, item_info: DataFrame) -> dict[str, pd.DataFrame]:
        apt_preprocess = AptPreProcessorBase(
            country_short=self.config.country_code_iso,
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            binary_feature_conditions=self.config.binary_feature_conditions,
            filters_to_apply=self.config.filters_to_apply,
            date_input_format=self.config.date_input_format,
        ).apt_promoai_pd

        apt_preprocess = self.add_item_info(apt_preprocess, item_info)

        apt_preprocess[c.VAT] = apt_preprocess[c.VAT].fillna(self.config.default_vat)

        return {"apt_promo_extract": apt_preprocess}

    @staticmethod
    def add_item_info(df: DataFrame, item_info: DataFrame) -> DataFrame:
        df = df.drop(columns=[c.PRICE]).merge(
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

        return df[
            ((df["DATE"] >= df[c.DAT_REC_START]) & (df["DATE"] <= df[c.DAT_REC_END])) | df[c.DAT_REC_START].isna()
        ].drop(columns=[c.DAT_REC_START, c.DAT_REC_END])
