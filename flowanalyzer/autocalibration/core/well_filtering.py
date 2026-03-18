"""Functions to filter for specific segments/wells in reference data"""

from functools import reduce

import pandas as pd

from flowanalyzer.preprocess_reference.core.constants import UNIX_TIMESTAMP_COLUMN


def filter_for_wells(
    reference_data: dict[str, pd.DataFrame],
    min_flowrate_per_phase: dict[str, float],
    max_flowrate_per_phase: dict[str, float],
) -> dict[str, pd.DataFrame]:
    """
    Filter reference data groups based on minimum and maximum flowrate per phase.

    Args:
        reference_data (dict[str, pd.DataFrame]): Dictionary of reference data per phase.
        min_flowrate_per_phase (dict[str, float]): Minimum flowrate per phase.
        max_flowrate_per_phase (dict[str, float]): Maximum flowrate per phase.
    Returns:
        dict[str, pd.DataFrame]: Filtered reference data per phase.
    """
    phase_valid_segments = {}
    for phase, df in reference_data.items():
        segment_stats = df.groupby(["segment"], as_index=False).agg(
            mean_value=("flowrate", "mean"),
            n_points=("flowrate", "size"),
            start_time=(UNIX_TIMESTAMP_COLUMN, "min"),
            end_time=(UNIX_TIMESTAMP_COLUMN, "max"),
        )

        phase_valid_segments[phase] = segment_stats.loc[
            (segment_stats["mean_value"] >= min_flowrate_per_phase[phase])
            & (segment_stats["mean_value"] <= max_flowrate_per_phase[phase]),
            ["segment"],
        ]

    valid_segments = reduce(
        lambda a, b: a.merge(b, how="inner", on="segment"), phase_valid_segments.values()
    )

    filtered_reference_data = {}
    for phase, df in reference_data.items():
        df_filtered = df.merge(valid_segments, on=["segment"], how="inner")
        filtered_reference_data[phase] = df_filtered

    return filtered_reference_data
