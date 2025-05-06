import pandas as pd

from promoai.utils import create_mapping, encode_data, get_encoded


def test_create_mapping():
    """Purpose of test is to see that function runs and output is correct"""

    COLUMN = "A"

    df = pd.DataFrame(
        columns=[COLUMN],
        data=[
            ["x"],
            ["x"],
            ["y"],
            ["z"],
            ["y"],
        ],
    )

    mapping_table = create_mapping(COLUMN, df, 1)

    correct_out_data = pd.DataFrame(
        columns=[COLUMN, get_encoded(COLUMN)],
        data=[
            ["x", 1],
            ["y", 2],
            ["z", 3],
        ],
    )

    pd.testing.assert_frame_equal(mapping_table.reset_index(drop=True), correct_out_data.reset_index(drop=True))


def test_encode_data():
    """Purpose of test is to see that function runs and output is correct"""

    COLUMN = "A"

    df = pd.DataFrame(
        columns=[COLUMN],
        data=[
            ["x"],
            ["x"],
            ["y"],
            ["z"],
            ["y"],
        ],
    )

    mapping_table = create_mapping(COLUMN, df, 1)

    mapping_tables = {"A": mapping_table}

    data_encoded = encode_data(df, mapping_tables)

    correct_out_data = pd.DataFrame(
        columns=[COLUMN, get_encoded(COLUMN)],
        data=[
            ["x", 1],
            ["x", 1],
            ["y", 2],
            ["y", 2],
            ["z", 3],
        ],
    )
    pd.testing.assert_frame_equal(
        data_encoded.sort_values("A").reset_index(drop=True),
        correct_out_data.sort_values("A").reset_index(drop=True),
    )
