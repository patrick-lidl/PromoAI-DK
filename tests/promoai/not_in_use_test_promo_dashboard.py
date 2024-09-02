import warnings

import pandas as pd
import pytest
from infrastructure_api.config_manager import load_configs

import promoai.utils.columns as c
from promoai.dashboard.promo_dashboard import AMOUNT_COLUMNS, WidgetsPromoAI
from promoai.promo_model import PromoModel


# NOTE: ipywidgets contains a lot of deprecated uses of traitlets, which is why we ignore warnings
@pytest.fixture(autouse=True)
def ignore_warnings():
    warnings.filterwarnings("ignore", category=DeprecationWarning)


pd.set_option("mode.chained_assignment", None)


test_item_assortment = "145363"
test_item_in_out = "1061"


class MockPromoModel(PromoModel):
    def __init__(self):
        self.baseline_demand = pd.DataFrame(
            data=[
                [test_item_assortment, DATA_DATE, 99],
                [test_item_in_out, DATA_DATE, 105],
            ],
            columns=[c.SRC_ORIG_ITEM_NR, c.DATE, c.BASELINE],
        )

        self.value_to_round_to = 0.1

        self.products_in_scope = [test_item_assortment, test_item_in_out]

    def predict(self, df, *args, **kwargs):
        df = pd.concat(
            [
                df.assign(**{c.PURCHASES_PROMO: 500, c.BASELINE: 200, c.QUANTILE: 0.1}),
                df.assign(**{c.PURCHASES_PROMO: 1500, c.BASELINE: 200, c.QUANTILE: 0.9}),
                df.assign(**{c.PURCHASES_PROMO: 1000, c.BASELINE: 200, c.QUANTILE: 0.5}),
            ]
        )

        # different prediction for in out to differentiate them in tests
        df[c.PURCHASES_PROMO] += (df[c.CATEGORY_1] == "IN_OUT") * 20

        return df


TRAIN_DATE = pd.to_datetime("2023-05-01")
DATA_DATE = TRAIN_DATE + pd.Timedelta(days=7 * 9)


class MockDataManager:
    train_date = TRAIN_DATE

    def __init__(self):
        pass

    def load(self, table_name, *args, **kwargs):
        if table_name == "promo_model":
            return MockPromoModel()
        elif table_name == "non_promo_price_in_out":
            return pd.DataFrame(
                columns=["SRC_ORIG_ITEM_NR", c.DATE, "PRICE"],
                data=[[test_item_in_out, DATA_DATE, 33]],
            )
        elif table_name == "active_item_info":
            return pd.DataFrame(
                data=[
                    [test_item_assortment, "ASSORTMENT", "A1", 20, 15, 10, 0.12, 2, 3],
                    [test_item_in_out, "IN_OUT", "A1", 100, 80, 50, 0.12, 2, 3],
                ],
                columns=MockWidgetsPromoAI.PRODUCT_INFORMATION_COLUMNS,
            )

        elif table_name == "preprocessed_data":
            return pd.DataFrame(data=[], columns=[c.SRC_ORIG_ITEM_NR, c.DATE, c.PURCHASES, c.PRICE])

        elif table_name == "historical_promo_predictions":
            return pd.DataFrame(
                data=[
                    [
                        test_item_assortment,
                        DATA_DATE,
                        100,
                        80,
                        10,
                        9,
                        True,
                        120,
                        "",
                        "FRI",
                        "SUN",
                        "ASSORTMENT",
                        1,
                        0,
                        0,
                        0,
                        0.5,
                        110,
                        20,
                    ],
                    [
                        test_item_in_out,
                        DATA_DATE,
                        100,
                        80,
                        10,
                        9,
                        True,
                        120,
                        "",
                        "FRI",
                        "SUN",
                        "IN_OUT",
                        1,
                        0,
                        0,
                        0,
                        0.5,
                        120,
                        30,
                    ],
                ],
                columns=[
                    c.SRC_ORIG_ITEM_NR,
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
                    c.TV,
                    c.GABLE,
                    c.BILLBOARD,
                    c.IN_AD,
                    c.QUANTILE,
                    c.PREDICTION,
                    c.BASELINE,
                ],
            )
        raise NotImplementedError(f"Table {table_name} not implemented")


class MockWidgetsPromoAI(WidgetsPromoAI):
    PRODUCT_INFORMATION_COLUMNS = [
        c.SRC_ORIG_ITEM_NR,
        c.CATEGORY_1,
        c.CATEGORY_2,
        c.PRICE,
        c.PROMO_PRICE,
        c.PRICE_BUYING,
        c.VAT,
        c.CASE_FACTOR,
        c.CASE_SIZE,
    ]

    def set_data_manager(self):
        self.data_manager = MockDataManager()
        self.train_date = TRAIN_DATE

    def load_file(self, *args, **kwargs):
        if self.initial_run:
            return None
        self.file_status = "load"

    def save_excel(self, *args, **kwargs):
        if self.initial_run:
            return None
        self.file_status = "save"

    def delete_file(self, *args, **kwargs):
        if self.initial_run:
            return None
        self.file_status = "delete"

    def get_all_files(self, *args, **kwargs):
        return ["file1", "file2"]


@pytest.fixture
def widgets(*args):
    widget_configs = load_configs("frontend/widgets")
    widgets = MockWidgetsPromoAI(widget_configs)
    widgets.setup_interactions()

    return widgets


def test_translate_dropdown_to_model_parameters(widgets: WidgetsPromoAI):
    widgets.translate_dropdown_to_model_parameters()


def test_update_item_then_price(widgets: WidgetsPromoAI):
    # test: if I update item, then price options should updated
    previous_price_options = widgets.get_options(c.PRICE)
    previous_price_options[-5:]
    widgets.update_value(c.SRC_ORIG_ITEM_NR, test_item_in_out)
    widgets.toggle("update")
    new_price_options = widgets.get_options(c.PRICE)
    assert new_price_options != previous_price_options


def test_stable_prices(widgets: WidgetsPromoAI):
    # test: if I change back item, then price options should be same as the first ones
    widgets.update_value(c.SRC_ORIG_ITEM_NR, test_item_assortment)
    widgets.toggle("update")

    previous_price_options = widgets.get_options(c.PRICE)

    widgets.update_value(c.SRC_ORIG_ITEM_NR, test_item_in_out)
    widgets.toggle("update")

    widgets.update_value(c.SRC_ORIG_ITEM_NR, test_item_assortment)
    widgets.toggle("update")

    new_price_options = widgets.get_options(c.PRICE)
    assert new_price_options == previous_price_options


def test_update_price(widgets: WidgetsPromoAI):
    # test: I can update price (and no wrongly implemented callback will revert it)
    new_price = widgets.get_options(c.PRICE)[2]
    widgets.update_value(c.PRICE, new_price)
    assert widgets.get_value(c.PRICE) == new_price


def test_show_current_product_info(widgets: WidgetsPromoAI):
    widgets.show_current_product_info()


def test_show_kpi_table(widgets: WidgetsPromoAI):
    widgets.show_item_kpis()


def test_show_demand_by_promo(widgets: WidgetsPromoAI):
    widgets.calculate_demand_by_promo()


def test_show_simulation_table(widgets: WidgetsPromoAI):
    widgets.toggle("add_item")
    widgets.show_output_kpis()
    widgets.show_output_kpis("ASSORTMENT")


def test_show_numbers_by_category(widgets: WidgetsPromoAI):
    widgets.show_numbers_by_category()


def test_show_demand_line(widgets: WidgetsPromoAI):
    widgets.calculate_demand_line()


def test_show_item_level_information(widgets: WidgetsPromoAI):
    widgets.calculate_item_level_information()


def test_show_key_takeaways(widgets: WidgetsPromoAI):
    widgets.show_key_takeaways()


def test_add_item(widgets: WidgetsPromoAI):
    widgets.update_value(c.SRC_ORIG_ITEM_NR, test_item_assortment)
    widgets.toggle("update")
    assert len(widgets.output_df) == 0

    widgets.toggle("update")
    widgets.toggle("add_item")
    assert len(widgets.output_df) == 1

    widgets.update_value(c.SRC_ORIG_ITEM_NR, test_item_in_out)
    widgets.toggle("update")
    widgets.toggle("add_item")
    assert len(widgets.output_df) == 2


def test_remove_item(widgets: WidgetsPromoAI):
    # setup
    widgets.update_value(c.SRC_ORIG_ITEM_NR, test_item_assortment)
    widgets.toggle("update")
    widgets.toggle("add_item")
    widgets.update_value(c.SRC_ORIG_ITEM_NR, test_item_in_out)
    widgets.toggle("update")
    widgets.toggle("add_item")

    # test remove
    widgets.toggle("update")
    widgets.toggle("remove_item")
    assert len(widgets.output_df) == 1

    widgets.update_value(c.SRC_ORIG_ITEM_NR, test_item_assortment)
    widgets.toggle("update")
    widgets.toggle("remove_item")
    assert len(widgets.output_df) == 0


def test_purchases_promo(widgets: WidgetsPromoAI):
    # test that it will change when changing product
    widgets.update_value(c.SRC_ORIG_ITEM_NR, test_item_assortment)
    widgets.toggle("update")

    current_value = widgets.get_value(c.PURCHASES_PROMO)

    widgets.update_value(c.SRC_ORIG_ITEM_NR, test_item_in_out)
    widgets.toggle("update")

    assert current_value != widgets.get_value(c.PURCHASES_PROMO)

    # test that if we change it, it will propagate
    NEW_VALUE = 1338

    widgets.update_value(c.PURCHASES_PROMO, NEW_VALUE)
    widgets.toggle("update")

    assert widgets.current_data_with_price[c.PURCHASES_PROMO].iloc[0] == NEW_VALUE
    assert widgets.current_data_with_price[c.PROMO_TURNOVER].iloc[0] == NEW_VALUE * widgets.get_value(c.PRICE)


def test_reset_button(widgets: WidgetsPromoAI):
    widgets.update_value(c.KAMPAGNE, "SID 1")
    widgets.toggle("reset_dropdowns")
    widgets.get_value(c.KAMPAGNE) != "SID 1"


def test_item_out_of_scope(widgets: WidgetsPromoAI):
    """If the user writes a wrong item, we don't want anything to crash"""

    widgets.update_value(c.SRC_ORIG_ITEM_NR, test_item_assortment)
    widgets.toggle("update")

    WRONG_ITEM = "31415926535"

    widgets.update_value(c.SRC_ORIG_ITEM_NR, WRONG_ITEM)
    widgets.toggle("update")

    # first we want to see that we don't have the wrong item
    assert widgets.current_item_information[c.SRC_ORIG_ITEM_NR].iloc[0] == test_item_assortment

    # second we want to see that when adding an item, we added the previous correct item
    widgets.toggle("add_item")
    added_items = list(widgets.output_df[c.SRC_ORIG_ITEM_NR])
    assert added_items == [test_item_assortment]

    # now we want to see that we can still do normal updates
    widgets.update_value(c.SRC_ORIG_ITEM_NR, test_item_in_out)
    widgets.toggle("update")
    assert widgets.current_item_information[c.SRC_ORIG_ITEM_NR].iloc[0] == test_item_in_out
    widgets.toggle("add_item")
    assert test_item_in_out in list(widgets.output_df[c.SRC_ORIG_ITEM_NR])


def test_update_all_amount_columns(widgets: WidgetsPromoAI):
    column = AMOUNT_COLUMNS[0]

    widgets.update_value(column, "999999")
    widgets.update_value(c.PURCHASES_PROMO, "100")
    widgets.toggle("update")
    assert widgets.get_value(column) != "999999"


def test_update_total_amount(widgets: WidgetsPromoAI):
    widgets.update_value("TOTAL_AMOUNT", "999999")
    for column in AMOUNT_COLUMNS:
        widgets.update_value(column, "100")
    widgets.toggle("update")
    assert widgets.get_value("TOTAL_AMOUNT") != "300"
