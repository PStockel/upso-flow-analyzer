import pandas as pd

from flowanalyzer.preprocess_reference.core import filter as mut

# -------------------- Utility: drop_specified_columns --------------------


def test_drop_specified_columns_case_insensitive_and_ignore_missing():
    df = pd.DataFrame({"A": [1], "b": [2], "C": [3]})
    out = mut.drop_specified_columns(df, columns_to_remove=["a", "X"])
    # "A" should be dropped case-insensitively; "X" ignored
    assert list(out.columns) == ["b", "C"]
    # original not modified
    assert list(df.columns) == ["A", "b", "C"]


# -------------------- Utility: filter_by_attributes_rules --------------------


def test_filter_by_attributes_rules_non_null_and_invalid_values():
    df = pd.DataFrame(
        {
            "a": [1, None, 3, 4],
            "b": ["ok", "bad", "ok", "bad"],
            "c": [10, 20, 30, 40],
        }
    )
    out = mut.filter_by_attributes_rules(
        df, required_non_null=["a"], invalid_values_per_col={"b": ["bad"]}
    )
    # rows with a==None and b=="bad" are dropped -> keep indexes 0 and 2
    assert out.reset_index(drop=True).equals(df.loc[[0, 2]].reset_index(drop=True))
