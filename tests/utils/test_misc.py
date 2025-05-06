import pandas as pd

from promoai.utils import full_union, get_salary_week


def test_full_union():
    """Purpose of test is to see that function runs and number of rows is correct"""

    df1 = pd.DataFrame(columns=["A"], data=[1, 2])
    df2 = pd.DataFrame(columns=["B"], data=["a", "b"])

    out_df = full_union(df1, df2)

    assert len(out_df) == 4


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
