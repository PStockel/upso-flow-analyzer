#!/usr/bin/env python3
"""Inspect Delta Lake tables using Polars."""

import polars as pl


def inspect(catalog: str = "fpa", schema: str = "emlichheim", table: str = "flow_velocity"):
    """Inspect a Delta Lake table.
    Args:
        catalog: The catalog name (default: fpa)
        schema: The schema name (default: emlichheim)
        table: The table name (default: flow_velocity)
    """
    table_path = f"az://deltalake/{catalog}/{schema}/{table}"

    df = pl.scan_delta(table_path, storage_options={"account_name": "stflowanalyzerdevnortheu"})

    print(f"Inspecting: {catalog}.{schema}.{table}")
    print(f"Path: {table_path}")
    print(f"Row count: {df.select(pl.len()).collect()}")

    print("\nSchema:")
    print("-" * 60)
    schema_dict = df.collect_schema()
    for col_name, dtype in schema_dict.items():
        print(f"  {col_name:<40} {dtype}")
    print("-" * 60)
