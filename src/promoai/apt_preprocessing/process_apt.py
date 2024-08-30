import pandas as pd
import utils.columns as c
from apt_preprocessing.apt_prep_base import AptPreProcessorBase
from infrastructure_api import Pipeline
from pandas.core.api import DataFrame


class ProcessApt(Pipeline):
    tables_to_save_on_snowflake = ["apt_promo_extract"]

    def run_content(self, active_item_info: DataFrame) -> dict[str, pd.DataFrame]:
        apt_preprocess = AptPreProcessorBase(
            country_short=self.config.country_code_iso,
            start_date=self.config.start_date,
            end_date=self.config.end_date,
            binary_feature_conditions=self.config.binary_feature_conditions,
            remove_row_entries_where_column_is_non_nullable=self.config.remove_row_entries_where_column_is_non_nullable,
            filters_to_apply=self.config.filters_to_apply,
            date_input_format=self.config.date_input_format,
        ).apt_promoai_pd

        apt_preprocess = apt_preprocess.merge(
            active_item_info[[c.SRC_ORIG_ITEM_NR, c.CATEGORY_1, c.CATEGORY_2, c.ITEM_GROUP, c.PRICE, c.VAT]],
            how="left",
            on=c.SRC_ORIG_ITEM_NR,
        )

        apt_preprocess[c.VAT] = apt_preprocess[c.VAT].fillna(self.config.default_vat)

        apt_preprocess = apt_preprocess.merge(
            active_item_info[[c.SRC_ORIG_ITEM_NR, c.CATEGORY_1, c.CATEGORY_2, c.ITEM_GROUP, c.PRICE, c.VAT]],
            how="left",
            on=c.SRC_ORIG_ITEM_NR,
        )

        apt_preprocess[c.VAT] = apt_preprocess[c.VAT].fillna(self.config.default_vat)

        return {"apt_promo_extract": apt_preprocess}
