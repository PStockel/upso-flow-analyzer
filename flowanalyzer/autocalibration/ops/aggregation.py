"""This module contains functions for aggregating flow data and embeddings."""

import numpy as np
from scipy import interpolate

from flowanalyzer.autocalibration.configs import AggregationConfig
from flowanalyzer.data.flowdata.flowdata import FlowData
from flowanalyzer.data.sensordata.embedding import Embedding


def interpolate_reference_data(
    reference: dict[str, FlowData],
    separator_sampling_time: float,
) -> dict[str, FlowData]:
    """
    Interpolate the reference data to a common time base.

    Args:
        reference (dict[str, FlowData]): Dictionary of FlowData objects indexed by their keys.
        separator_sampling_time (float): The time interval for interpolation in seconds.

    Returns:
        dict[str, FlowData]: Dictionary of FlowData objects with interpolated timestamps and flow
            rates.
    """

    min_time = -1
    max_time = np.inf
    for reference_item in reference.values():
        min_time = max(min_time, reference_item.timestamps.min())
        max_time = min(max_time, reference_item.timestamps.max())
    common_reference_time = np.arange(min_time, max_time, separator_sampling_time)

    # remove sections from common_reference_time that are not covered by all references
    for timestamp in common_reference_time:
        check_valid = True
        for reference_item in reference.values():
            check_valid = check_valid and np.any(
                abs(reference_item.timestamps - timestamp) < 1.5 * separator_sampling_time,
            )
        if not check_valid:
            common_reference_time = np.delete(
                common_reference_time,
                np.where(common_reference_time == timestamp),
            )

    # interpolate reference data to common time base
    for reference_item in reference.values():
        reference_time = np.array([reference_item.timestamps])
        reference_array = np.array([reference_item.flowrates])

        f = interpolate.interp1d(
            np.squeeze(reference_time),
            np.squeeze(reference_array),
            fill_value="extrapolate",
        )

        reference_time = common_reference_time
        reference_array = f(common_reference_time)

        reference_item.timestamps = reference_time
        reference_item.flowrates = reference_array

    return reference


def aggregate_training_data(
    embeddings: list[Embedding],
    reference: dict[str, FlowData],
    config: AggregationConfig,
) -> tuple[dict[str, list[Embedding]], dict[str, FlowData]]:
    """
    Aggregate the training data by averaging embeddings and reference data
    over specified time intervals.

    Args:
        embeddings (list[Embedding]): List of Embedding objects to be aggregated.
        reference (dict[str,FlowData]): Dictionary of FlowData objects indexed by their keys.
        config (AggregationConfig): Configuration object containing aggregation settings.
    Returns:
        tuple: A tuple containing two dictionaries:
            - embeddings (dict[str, list[Embedding]]): Aggregated embeddings indexed by phase.
            - reference (dict[str, FlowData]): Aggregated reference data indexed by phase.
    """
    embedding_timestamps = np.array([embedding.timestamp for embedding in embeddings])
    embedding_array = np.array([embedding.embedding_data for embedding in embeddings])

    if config.interpolate_reference_data:
        reference = interpolate_reference_data(
            reference=reference, separator_sampling_time=config.separator_sampling_time
        )

        if config.combine_to_liquid:
            reference["liquid"] = FlowData(
                phase_name="liquid",
                timestamps=reference["water"].timestamps,
                flowrates=reference["water"].flowrates + reference["oil"].flowrates,
            )
            del reference["water"]
            del reference["oil"]

    embeddings = {}

    for phase, reference_item in reference.items():
        reference_time = np.array([reference_item.timestamps])
        reference_array = np.array([reference_item.flowrates])

        embeddings_aggregated = []
        timestamps_aggregated = []
        reference_aggregated = []

        last_timestamp = reference_time[0, 0] - config.separator_sampling_time
        for reference_idx, timestamp in enumerate(np.squeeze(reference_time)):
            if (
                config.separator_sampling_time * 0.5
                < timestamp - last_timestamp
                < config.separator_sampling_time * 1.5
            ):
                embedding_section = embedding_array[
                    np.bitwise_and(
                        embedding_timestamps > last_timestamp,
                        embedding_timestamps <= timestamp,
                    )
                ]
                if embedding_section.shape[0] > 0:
                    embeddings_aggregated.append(np.mean(embedding_section, axis=0))
                    timestamps_aggregated.append(timestamp)
                    reference_aggregated.append(reference_array[0, reference_idx])

            last_timestamp = timestamp

        reference[phase] = FlowData(
            phase_name=phase,
            timestamps=np.array(timestamps_aggregated),
            flowrates=np.array(reference_aggregated),
        )
        embeddings[phase] = [
            Embedding(timestamp=timestamps_aggregated[idx], embedding_data=embedding)
            for idx, embedding in enumerate(embeddings_aggregated)
        ]

    return embeddings, reference


def aggregate_test_data(
    estimations: dict[str, FlowData],
    reference: dict[str, FlowData],
    combine_to_liquid: bool,
    separator_sampling_time: float,
) -> tuple[dict[str, FlowData], dict[str, FlowData]]:
    """
    Interpolate the reference data.
    Args:
        estimations (dict[str, FlowData]): Dictionary of FlowData objects containing the flow
            estimations indexed by their keys.
        reference (dict[str, FlowData]): Dictionary of FlowData objects containing the reference
            data indexed by their keys.
        combine_to_liquid (bool): Whether to combine water and oil phases into a single liquid
            phase.
        separator_sampling_time (float): The time interval for interpolation in seconds.
    Returns:
        tuple: A tuple containing two dictionaries:
            - estimations (dict[str, FlowData]): Aggregated flow estimations indexed by phase
            - reference (dict[str, FlowData]): Aggregated reference data indexed by phase.
    """

    if interpolate_reference_data:
        reference = interpolate_reference_data(
            reference=reference,
            separator_sampling_time=separator_sampling_time,
        )

        if combine_to_liquid:
            reference["liquid"] = FlowData(
                phase_name="liquid",
                timestamps=reference["water"].timestamps,
                flowrates=reference["water"].flowrates + reference["oil"].flowrates,
            )
            del reference["water"]
            del reference["oil"]

    for phase, reference_item in reference.items():
        reference_time = np.array([reference_item.timestamps])
        reference_array = np.array([reference_item.flowrates])

        estimation_time = np.array([estimations[phase].timestamps])
        estimation_array = np.array([estimations[phase].flowrates])

        estimations_aggregated = []
        timestamps_aggregated = []
        reference_aggregated = []

        last_timestamp = reference_time[0, 0] - separator_sampling_time
        for reference_idx, timestamp in enumerate(np.squeeze(reference_time)):
            if (
                separator_sampling_time * 0.5
                < timestamp - last_timestamp
                < separator_sampling_time * 1.5
            ):
                estimation_section = estimation_array[
                    np.bitwise_and(estimation_time > last_timestamp, estimation_time <= timestamp)
                ]
                if estimation_section.shape[0] > 0:
                    estimations_aggregated.append(np.mean(estimation_section, axis=0))
                    timestamps_aggregated.append(timestamp)
                    reference_aggregated.append(reference_array[0, reference_idx])

            last_timestamp = timestamp

        reference[phase] = FlowData(
            phase_name=phase,
            timestamps=np.array(timestamps_aggregated),
            flowrates=np.array(reference_aggregated),
        )
        estimations[phase] = FlowData(
            phase_name=phase,
            timestamps=np.array(timestamps_aggregated),
            flowrates=np.array(estimations_aggregated),
        )

    return estimations, reference


def aggregate_embeddings(
    embeddings: list[Embedding],
    separator_sampling_time: float,
    combine_to_liquid: bool,
) -> dict[str, Embedding]:
    """
    Interpolate the reference data.

    Args:
        embeddings (list[Embedding]): List of Embedding objects containing the embedding data.
        separator_sampling_time (float): The time interval for aggregation in seconds.
        combine_to_liquid (bool): Whether to combine water and oil phases into a single liquid
            phase.
    Returns:
        dict: A dictionary containing aggregated embeddings indexed by phase.
    """

    embedding_timestamps = np.array([embedding.timestamp for embedding in embeddings])
    embedding_array = np.array([embedding.embedding_data for embedding in embeddings])

    min_time = embedding_timestamps.min()
    max_time = embedding_timestamps.max()
    common_reference_time = np.arange(min_time, max_time, separator_sampling_time)

    if combine_to_liquid:
        phases = ["liquid", "gas"]
    else:
        phases = ["water", "oil", "gas"]
    embeddings = {}

    for phase in phases:
        # TODO: this does the same for all phases and does not use the phase information.
        # If this is correct, process the data one time and apply to all phases.
        # If not, use the phase information to select the correct data.
        embeddings_aggregated = []
        timestamps_aggregated = []

        last_timestamp = common_reference_time[0] - separator_sampling_time
        for timestamp in np.squeeze(common_reference_time):
            embedding_section = embedding_array[
                np.bitwise_and(
                    embedding_timestamps > last_timestamp,
                    embedding_timestamps <= timestamp,
                )
            ]
            if embedding_section.shape[0] > 0:
                embeddings_aggregated.append(np.mean(embedding_section, axis=0))
                timestamps_aggregated.append(timestamp)

            last_timestamp = timestamp

        embeddings[phase] = [
            Embedding(timestamp=timestamps_aggregated[idx], embedding_data=embedding)
            for idx, embedding in enumerate(embeddings_aggregated)
        ]

    return embeddings
