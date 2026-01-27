"""Unit tests for CatalogEntry class in flowanalyzer.utils.catalog."""

import pytest
from pydantic import ValidationError

from flowanalyzer.utils.catalog import CatalogEntry


def test_catalog_entry_initialization():
    """Tests that CatalogEntry can be initialized with valid catalog, schema, and table."""
    entry = CatalogEntry(catalog_name="my_catalog", schema_name="my_schema", table_name="my_table")

    assert entry.catalog_name == "my_catalog"
    assert entry.schema_name == "my_schema"
    assert entry.table_name == "my_table"


def test_full_name_property():
    """Tests that full_name property returns correctly formatted string."""
    entry = CatalogEntry(catalog_name="catalog1", schema_name="schema1", table_name="table1")

    assert entry.full_name == "catalog1.schema1.table1"


def test_full_name_with_valid_special_characters():
    """Tests full_name with hyphens and underscores (valid Azure Blob Storage characters)."""
    entry = CatalogEntry(
        catalog_name="my-catalog", schema_name="my_schema_v2", table_name="user_data_2024"
    )

    assert entry.full_name == "my-catalog.my_schema_v2.user_data_2024"


def test_equality():
    """Tests that two CatalogEntry instances with same values are equal."""
    entry1 = CatalogEntry(catalog_name="cat", schema_name="sch", table_name="tab")
    entry2 = CatalogEntry(catalog_name="cat", schema_name="sch", table_name="tab")

    assert entry1 == entry2


def test_inequality():
    """Tests that CatalogEntry instances with different values are not equal."""
    entry1 = CatalogEntry(catalog_name="cat1", schema_name="sch", table_name="tab")
    entry2 = CatalogEntry(catalog_name="cat2", schema_name="sch", table_name="tab")

    assert entry1 != entry2


@pytest.mark.parametrize(
    "catalog,schema,table,expected_full_name",
    [
        ("catalog", "schema", "table", "catalog.schema.table"),
        ("main", "public", "users", "main.public.users"),
        ("analytics", "staging", "events_2024", "analytics.staging.events_2024"),
        ("data_warehouse", "dbo", "dim_customer", "data_warehouse.dbo.dim_customer"),
        ("my-catalog", "my_schema", "my-table_v2", "my-catalog.my_schema.my-table_v2"),
    ],
)
def test_full_name_parametrized(catalog, schema, table, expected_full_name):
    """Tests full_name property with various valid input combinations."""
    entry = CatalogEntry(catalog_name=catalog, schema_name=schema, table_name=table)

    assert entry.full_name == expected_full_name


@pytest.mark.parametrize(
    "catalog,schema,table",
    [
        ("my.catalog", "schema", "table"),  # dot not allowed
        ("catalog", "my schema", "table"),  # space not allowed
        ("catalog", "schema", "table!"),  # special char not allowed
        ("catalog@123", "schema", "table"),  # @ not allowed
        ("catalog", "schema#1", "table"),  # # not allowed
        ("", "schema", "table"),  # empty string not allowed
    ],
)
def test_invalid_characters_raise_validation_error(catalog, schema, table):
    """Tests that invalid characters in catalog, schema, or table raise ValidationError."""
    with pytest.raises(ValidationError):
        CatalogEntry(catalog_name=catalog, schema_name=schema, table_name=table)
