from unittest.mock import MagicMock

import pandas as pd

from flowanalyzer.preprocess_reference.core import standardize as standardize_ops


class DummyConfig:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def __bool__(self):
        return True


class DummyStandardizeConfig:
    def __init__(self):
        self.standardize_column_names = DummyColumnNamesConfig()
        self.standardize_timestamp = None
        self.clean_redundant_columns = False
        self.clean_redundant_rows = False
        self.convert_units = DummyConvertUnitsConfig(
            unit_map={}
        )  # must not be None (code assumes attr access)
        self.replace_characters = None


class DummyColumnNamesConfig:
    def __init__(self):
        self.replacements = {}
        self.index_mappings = None


class DummyGroup:
    def __init__(self, data, unit):
        self.data = data
        self.unit = unit


def test_standardize_reference_df():
    logger = MagicMock()
    df = pd.DataFrame({"A": [1, 2]})
    unit = "m3"
    params = DummyStandardizeConfig()
    result = standardize_ops.standardize_reference_data(
        reference_group=DummyGroup(data=df, unit=unit),
        standardize_config=params,
        logger=logger,
    )
    # Do not assert on dataclass type; just ensure expected attributes exist
    assert hasattr(result, "data") and isinstance(result.data, pd.DataFrame)
    assert getattr(result, "unit", None) == unit


def test_standardize_column_names():
    df = pd.DataFrame({"A ": [1], "B": [2]})
    unit = "m3"
    params = DummyColumnNamesConfig()
    result = standardize_ops.standardize_column_names(
        reference_data=df,
        unit=unit,
        index_mappings=params.index_mappings,
        replacements=params.replacements,
    )
    assert isinstance(result, pd.DataFrame)


def test_clean_redundant_columns():
    df = pd.DataFrame({"A": [1], "B": [2]})
    result = standardize_ops.clean_redundant_columns(df)
    assert isinstance(result, pd.DataFrame)


def test_clean_redundant_rows():
    # DataFrame must have 'unix_timestamp' and 'Time' columns for dedup
    df = pd.DataFrame({"unix_timestamp": [1, 1], "time": ["a", "b"], "A": [1, 1]})
    result = standardize_ops.clean_redundant_rows(df)
    assert isinstance(result, pd.DataFrame)


def test_dedup_by_unix_time():
    # DataFrame must have 'unix_timestamp' and 'Time' columns for dedup
    df = pd.DataFrame({"unix_timestamp": [1, 1, 2], "time": ["a", "b", "c"], "A": [1, 2, 3]})
    result = standardize_ops._dedup_by_unix_time(df)
    assert isinstance(result, pd.DataFrame)


class DummyConvertUnitsConfig:
    def __init__(self, unit_map=None):
        self.unit_map = unit_map or {}


class DummyReplaceCharactersConfig:
    def __init__(self, columns=None, characters_to_replace=None):
        self.columns = columns or []
        self.characters_to_replace = characters_to_replace or {}


def test_convert_units():
    df = pd.DataFrame({"pressure": [1, 2], "temperature": [32, 212]})
    unit = "m3"
    param = DummyConvertUnitsConfig(
        unit_map={"pressure": {"psi": "kPa"}, "temperature": {"F": "C"}}
    )
    logger = MagicMock()
    result = standardize_ops.convert_units(df, unit, param.unit_map, logger=logger)
    assert abs(result["pressure"][0] - 6.89476) < 1e-5
    assert abs(result["temperature"][0] - 0) < 1e-5
    assert abs(result["temperature"][1] - 100) < 1e-5


def test_replace_characters():
    df = pd.DataFrame({"col1": ["a-b", "c-d"], "col2": ["x/y", "y/z"]})
    param = DummyReplaceCharactersConfig(
        columns=["col1", "col2"], characters_to_replace={"-": "_", "/": "_"}
    )
    result = standardize_ops.replace_characters(df, param.columns, param.characters_to_replace)
    assert result["col1"].tolist() == ["a_b", "c_d"]
    assert result["col2"].tolist() == ["x_y", "y_z"]
