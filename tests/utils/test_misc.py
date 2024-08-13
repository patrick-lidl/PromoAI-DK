import columns as c
import pandas as pd
from misc import (
    DAYS_OF_WEEK,
    check_day_is_monday,
    full_union,
    get_closest_value,
    get_days_between_two_days,
    get_salary_week,
    get_unique_list,
    left_anti_join,
    make_columns_in_order,
)


def test_get_unique_list():
    """Purpose of test is to see that function runs and output is correct"""
    ls = [1, 2, 2, 3]
    assert get_unique_list(ls) == [1, 2, 3]


def test_full_union():
    """Purpose of test is to see that function runs and number of rows is correct"""

    df1 = pd.DataFrame(columns=["A"], data=[1, 2])
    df2 = pd.DataFrame(columns=["B"], data=["a", "b"])

    out_df = full_union(df1, df2)

    assert len(out_df) == 4


def test_left_anti_join():
    """Purpose of test is to see that function runs and output is correct"""
    ids = [c.SRC_ORIG_ITEM_NR, c.DATE]
    df1 = pd.DataFrame(columns=ids, data=[["A", 1], ["B", 1]])
    df2 = pd.DataFrame(columns=ids, data=[["A", 1]])

    out = left_anti_join(df1, df2, ids)
    assert len(out) == 1
    assert out[c.SRC_ORIG_ITEM_NR].iloc[0] == "B"


def test_get_days_between_two_days():
    """Purpose of test is to see that function runs and output is correct"""

    day_1 = DAYS_OF_WEEK[0]
    day_2 = DAYS_OF_WEEK[3]

    assert get_days_between_two_days(day_1, day_2) == 4
    assert get_days_between_two_days(day_2, day_1) == 5
    assert get_days_between_two_days(day_1, day_1) == 1


def test_salary_week():
    """Purpose of test is to see that function runs and output is correct"""

    series = pd.Series(
        [
            "2022-11-21",  # salary week, 25 on Friday
            "2022-09-19",  # salary week, 25 on Sunday
            "2022-11-28",  # not salary week
            "2022-09-26",  # not salary week
            "2022-11-14",  # not salary week
            "2022-09-12",  # not salary week
        ]
    )
    series = pd.to_datetime(series)

    out = get_salary_week(series)

    assert out.tolist() == [1, 1, 0, 0, 0, 0]


def test_check_day_is_monday():
    """Purpose of test is to see that function runs and output is correct"""

    assert not check_day_is_monday(pd.to_datetime("2022-11-20"))
    assert check_day_is_monday(pd.to_datetime("2022-11-21"))
    assert not check_day_is_monday(pd.to_datetime("2022-11-22"))
    assert not check_day_is_monday(pd.to_datetime("2022-11-23"))


def test_make_columns_in_order():
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6], "C": [7, 8, 9], "D": [10, 11, 12]})
    column_order = ["C", "A", "E", "B"]
    sorted_df = make_columns_in_order(df, column_order)

    assert list(sorted_df.columns) == ["C", "A", "B", "D"]


def test_get_closest_value():
    assert get_closest_value([1.2, 2.3, 3.4, 4.5], 3.0) == 3.4
    assert get_closest_value([1.2, 2.3, 3.4, 4.5], 2.0) == 2.3
    assert get_closest_value([1.2, 2.3, 3.4, 4.5], 4.7) == 4.5
