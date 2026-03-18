"""Functions for segmenting reference data"""

import pandas as pd

from flowanalyzer.preprocess_reference.core.changepoints import detect_change_points
from flowanalyzer.preprocess_reference.core.constants import UNIX_TIMESTAMP_COLUMN


def segment_wells(
    reference_data: dict[str, pd.DataFrame],
    timestamp_maxdiff: int,
    timestamp_clusterdiff: int,
) -> dict[str, pd.DataFrame]:
    """
    Segment reference data based on change points detected in the data.
    Args:
        reference_data (dict[str, ReferenceDataGroup]): Dictionary of reference data per phase.
        timestamp_maxdiff (int): Maximum time difference (in seconds) to consider a gap
            as a change point.
        timestamp_clusterdiff (int): Time threshold (in seconds) to cluster detected change
            points.
    Returns:
        dict[str, ReferenceDataGroup]: Segmented reference data per phase.
    """

    reference_arrays = []
    timestamps_arrays = []
    for df in reference_data.values():
        reference_arrays.append(df["flowrate"].to_numpy())
        timestamps_arrays.append(df[UNIX_TIMESTAMP_COLUMN].to_numpy())
        df["segment"] = 0

    change_points = detect_change_points(
        timestamps_list=timestamps_arrays,
        signal_list=reference_arrays,
        timestamp_maxdiff_threshold=timestamp_maxdiff,
        timestamp_cluster_threshold=timestamp_clusterdiff,
    )

    for cp in change_points:
        for df in reference_data.values():
            df.loc[df[UNIX_TIMESTAMP_COLUMN] >= cp, "segment"] = cp

    return reference_data
