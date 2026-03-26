"""Functions to filter for specific segments/wells in reference data"""

from functools import reduce

import polars as pl


def filter_for_wells(
    reference_data: dict[str, pl.DataFrame],
    min_flowrate_per_phase: dict[str, float],
    max_flowrate_per_phase: dict[str, float],
) -> dict[str, pl.DataFrame]:
    """
    Filter reference data groups based on minimum and maximum flowrate per phase.

    Args:
        reference_data (dict[str, pl.DataFrame]): Dictionary of reference data per phase.
        min_flowrate_per_phase (dict[str, float]): Minimum flowrate per phase.
        max_flowrate_per_phase (dict[str, float]): Maximum flowrate per phase.
    Returns:
        dict[str, pl.DataFrame]: Filtered reference data per phase.
    """
    phase_valid_segments = {}
    for phase, df in reference_data.items():
        segment_stats = df.group_by("segment", maintain_order=False).agg(
            [
                pl.col("flowrate").mean().alias("mean_value"),
                pl.col("flowrate").len().alias("n_points"),
                pl.col("unix_timestamp").min().alias("start_time"),
                pl.col("unix_timestamp").max().alias("end_time"),
            ]
        )

        phase_valid_segments[phase] = segment_stats.filter(
            (pl.col("mean_value") >= min_flowrate_per_phase[phase])
            & (pl.col("mean_value") <= max_flowrate_per_phase[phase])
        ).select("segment")

    # Inner join all valid segments from all phases
    valid_segments = reduce(
        lambda a, b: a.join(b, on="segment", how="inner"), phase_valid_segments.values()
    )

    filtered_reference_data = {}
    for phase, df in reference_data.items():
        df_filtered = df.join(valid_segments, on="segment", how="inner")
        filtered_reference_data[phase] = df_filtered

    return filtered_reference_data
