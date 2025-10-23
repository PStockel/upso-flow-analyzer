"""This module contains functions for aggregating flow data and embeddings."""

import numpy as np

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.flow.reference import interpolate_reference_data
from flowanalyzer.data.sensor.embedding import Embedding


def aggregate_embeddings_to_reference(
    embeddings: list[Embedding],
    reference_flowdata: dict[str, list[FlowData]],
    separator_sampling_time: float,
    aligned_timestamps_between_phases: bool,
    combine_to_liquid: bool,
) -> tuple[dict[str, list[Embedding]], dict[str, list[FlowData]]]:
    """
    Aggregate the training data by averaging embeddings and reference data
    over specified time intervals.

    Args:
        embeddings (list[Embedding]): List of Embedding objects to be aggregated.
        reference_flowdata (dict[str,list[FlowData]]): Dictionary of lists of FlowData objects
            indexed by phase
        separator_sampling_time (float): Time interval for aggregation.
        aligned_timestamps_between_phases (bool): Whether to align timestamps between phases.
        config (AggregationConfig): Configuration object containing aggregation settings.
    Returns:
        tuple: A tuple containing two dictionaries:
            - embeddings (dict[str, list[Embedding]]): Aggregated embeddings indexed by phase.
            - reference (dict[str, list[FlowData]]): Aggregated reference data indexed by phase.
    """

    embedding_timestamps = np.array([embedding.timestamp for embedding in embeddings])
    embedding_array = np.array([embedding.embedding_data for embedding in embeddings])

    if aligned_timestamps_between_phases:
        reference_flowdata = interpolate_reference_data(
            reference_flowdata=reference_flowdata,
            separator_sampling_time=separator_sampling_time,
        )

        if combine_to_liquid:
            reference_flowdata["liquid"] = [
                FlowData(
                    phase_name="liquid",
                    timestamp=reference_flowdata["water"][idx].timestamp,
                    flowrate=reference_flowdata["water"][idx].flowrate
                    + reference_flowdata["oil"][idx].flowrate,
                )
                for idx in range(len(reference_flowdata["water"]))
            ]
            del reference_flowdata["water"]
            del reference_flowdata["oil"]
    else:
        reference_times = np.array(
            [flowdata.timestamp for flowdata in next(iter(reference_flowdata.values()))]
        )
        separator_sampling_time = np.median(np.diff(reference_times))

    embeddings_out = {}

    for phase, reference_item in reference_flowdata.items():
        reference_time = np.array(
            [reference_item[idx].timestamp for idx in range(len(reference_item))]
        )
        reference_array = np.array(
            [reference_item[idx].flowrate for idx in range(len(reference_item))]
        )

        embeddings_aggregated = []
        timestamps_aggregated = []
        reference_aggregated = []

        last_timestamp = reference_time[0] - separator_sampling_time
        for reference_idx, timestamp in enumerate(np.squeeze(reference_time)):
            if (
                separator_sampling_time * 0.5
                < timestamp - last_timestamp
                < separator_sampling_time * 1.5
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
                    reference_aggregated.append(reference_array[reference_idx])

            last_timestamp = timestamp

        reference_flowdata[phase] = [
            FlowData(
                phase_name=phase,
                timestamp=timestamps_aggregated[idx],
                flowrate=reference_aggregated[idx],
            )
            for idx in range(len(timestamps_aggregated))
        ]

        embeddings_out[phase] = [
            Embedding(timestamp=timestamps_aggregated[idx], embedding_data=embedding)
            for idx, embedding in enumerate(embeddings_aggregated)
        ]

    return embeddings_out, reference_flowdata


def aggregate_flowdata_to_reference(
    estimations: dict[str, list[FlowData]],
    reference_flowdata: dict[str, list[FlowData]],
    separator_sampling_time: int,
    aligned_timestamps_between_phases: bool,
    combine_to_liquid: bool,
) -> tuple[dict[str, list[FlowData]], dict[str, list[FlowData]]]:
    """
    Aggregate the test data by averaging the flowestimations based on the reference data timestamps
    Args:
        estimations (dict[str, list[FlowData]]): Dictionary of Lists FlowData objects containing
            the flow estimations indexed by their keys.
        reference (dict[str, list[FlowData]]): Dictionary of Lists FlowData objects containing the
            reference data indexed by their keys.
        config (AggregationConfig): Configuration object for aggregation.
    Returns:
        tuple: A tuple containing two dictionaries:
            - estimations (dict[str, list[FlowData]]): Aggregated flow estimations indexed by phase
            - reference (dict[str, list[FlowData]]): Aggregated reference data indexed by phase.
    """

    if aligned_timestamps_between_phases:
        reference_flowdata = interpolate_reference_data(
            reference_flowdata=reference_flowdata,
            separator_sampling_time=separator_sampling_time,
        )

        if combine_to_liquid:
            reference_flowdata["liquid"] = [
                FlowData(
                    phase_name="liquid",
                    timestamp=reference_flowdata["water"][idx].timestamp,
                    flowrate=reference_flowdata["water"][idx].flowrate
                    + reference_flowdata["oil"][idx].flowrate,
                )
                for idx in range(len(reference_flowdata["water"]))
            ]
            del reference_flowdata["water"]
            del reference_flowdata["oil"]
    else:
        reference_times = np.array(
            [flowdata.timestamp for flowdata in next(iter(reference_flowdata.values()))]
        )
        separator_sampling_time = np.median(np.diff(reference_times))

    for phase, reference_item in reference_flowdata.items():
        reference_time = np.array(
            [reference_item[idx].timestamp for idx in range(len(reference_item))]
        )
        reference_array = np.array(
            [reference_item[idx].flowrate for idx in range(len(reference_item))]
        )

        estimation_time = np.array(
            [estimations[phase][idx].timestamp for idx in range(len(estimations[phase]))]
        )
        estimation_array = np.array(
            [estimations[phase][idx].flowrate for idx in range(len(estimations[phase]))]
        )
        outlier_array = np.array(
            [estimations[phase][idx].outlier_score for idx in range(len(estimations[phase]))]
        )

        estimations_aggregated = []
        timestamps_aggregated = []
        reference_aggregated = []
        outlier_scores_aggregated = []

        last_timestamp = reference_time[0] - separator_sampling_time
        for reference_idx, timestamp in enumerate(np.squeeze(reference_time)):
            if (
                separator_sampling_time * 0.5
                < timestamp - last_timestamp
                < separator_sampling_time * 1.5
            ):
                estimation_section = estimation_array[
                    np.bitwise_and(estimation_time > last_timestamp, estimation_time <= timestamp)
                ]
                outliers_section = outlier_array[
                    np.bitwise_and(estimation_time > last_timestamp, estimation_time <= timestamp)
                ]
                if estimation_section.shape[0] > 0:
                    estimations_aggregated.append(np.mean(estimation_section, axis=0))
                    outlier_scores_aggregated.append(np.mean(outliers_section, axis=0))
                    timestamps_aggregated.append(timestamp)
                    reference_aggregated.append(reference_array[reference_idx])

            last_timestamp = timestamp

        reference_flowdata[phase] = [
            FlowData(
                phase_name=phase,
                timestamp=timestamps_aggregated[idx],
                flowrate=reference_aggregated[idx],
            )
            for idx in range(len(timestamps_aggregated))
        ]
        estimations[phase] = [
            FlowData(
                phase_name=phase,
                timestamp=timestamps_aggregated[idx],
                flowrate=estimations_aggregated[idx],
                outlier_score=outlier_scores_aggregated[idx],
            )
            for idx in range(len(timestamps_aggregated))
        ]

    return estimations, reference_flowdata


def distribute_embeddings_to_phases(
    embeddings: list[Embedding],
    combine_to_liquid: bool,
) -> dict[str, Embedding]:
    """
    Distribute embeddings to their phases defined in the configuration.

    Args:
        embeddings (list[Embedding]): List of Embedding objects containing the embedding data.
        config (AggregationConfig): Configuration object for aggregation.
    Returns:
        dict: A dictionary containing embeddings for each phase.
    """

    if combine_to_liquid:
        phases = ["liquid", "gas"]
    else:
        phases = ["water", "oil", "gas"]

    embeddings_per_phase = {}
    for phase in phases:
        embeddings_per_phase[phase] = embeddings.copy()

    return embeddings_per_phase
