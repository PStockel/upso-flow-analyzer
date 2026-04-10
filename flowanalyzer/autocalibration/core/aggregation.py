"""This module contains classes and functions for aggregating flow data and embeddings."""

import logging
from pathlib import Path

import numpy as np

from flowanalyzer.data.baseparameters import BaseParameters
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.flow.reference import interpolate_reference_data
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import generate_datafiles_with_timestamps
from flowanalyzer.utils.filenames import Dirnames, Filenames


class AggregationParams(BaseParameters):
    """
    Class to hold aggregation parameters for embedding data.
    """

    hist_bins: np.ndarray | None
    hist_min: np.ndarray | None
    hist_max: np.ndarray | None

    n_hist_bins: int
    hist_minmax_metric: str
    add_histogram_features: bool = False
    combine_to_liquid: bool = False
    aligned_timestamps_between_phases: bool = False
    separator_sampling_time: float

    def __init__(
        self,
        total_data_seen: int = 0,
        combine_to_liquid: bool = False,
        aligned_timestamps_between_phases: bool = False,
        separator_sampling_time: float = 15 * 60.0,
        hist_minmax_metric: str = "perc",
        add_histogram_features: bool = False,
        n_hist_bins: int = 5,
        hist_bins: np.ndarray | None = None,
        hist_min: np.ndarray | None = None,
        hist_max: np.ndarray | None = None,
    ):
        """
        Initialize the AggregationParams instance.

        Args:
            total_data_seen: Total amount of data seen for these parameters. Default is 0.
            combine_to_liquid: Whether to combine water and oil phases into a single liquid phase.
                Default is False.
            aligned_timestamps_between_phases: Whether to align timestamps between phases by
                interpolating reference data. Default is False.
            separator_sampling_time: Expected sampling time interval for reference data, used for
                interpolation and alignment. Default is 15 minutes (900 seconds).
            add_histogram_features: Whether to add histogram features to the aggregated embeddings.
                Default is False.
            hist_minmax_metric: Method to calculate histogram range, either 'perc' for percentiles
                or 'minmax' for min and max values. Default is 'perc'.
            n_hist_bins: Number of bins to use for histogram features if add_histogram_features is
                True. Default is 5.
            hist_bins: histogram bins to use for histogram feature calculation. Calculated in
                update step. Default is None.
            hist_min: Minimum values for histogram bins. Calculated in update step. Default is None.
            hist_max: Maximum values for histogram bins. Calculated in update step. Default is None.
        """
        super().__init__(total_data_seen=total_data_seen)

        self.hist_minmax_metric = hist_minmax_metric
        self.add_histogram_features = add_histogram_features
        self.n_hist_bins = n_hist_bins
        self.combine_to_liquid = combine_to_liquid
        self.aligned_timestamps_between_phases = aligned_timestamps_between_phases
        self.separator_sampling_time = separator_sampling_time

        self.hist_bins = hist_bins
        self.hist_min = hist_min
        self.hist_max = hist_max

    @classmethod
    def get_file_path(cls, subdir: str | Path = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as
        subdir/Dirnames.parameters/Filenames.aggregation_parameters.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from.
        Returns:
            Path to the file path for the aggregation parameters.
        """
        return Path(
            *[
                subdir,
                Dirnames.parameters,
                Filenames.aggregation_parameters,
            ]
        )

    def as_dict(self) -> dict:
        """
        Convert the AggregationParameters instance to a dictionary.

        Returns:
            dict: Dictionary representation of the aggregation parameters.
        """
        return {
            **super().as_dict(),
            "hist_bins": self.hist_bins,
            "hist_min": self.hist_min,
            "hist_max": self.hist_max,
            "n_hist_bins": self.n_hist_bins,
            "hist_minmax_metric": self.hist_minmax_metric,
            "add_histogram_features": self.add_histogram_features,
            "combine_to_liquid": self.combine_to_liquid,
            "aligned_timestamps_between_phases": self.aligned_timestamps_between_phases,
            "separator_sampling_time": self.separator_sampling_time,
        }

    def apply_to_embeddings(
        self,
        data: list[Embedding],
        reference_flowdata: dict[str, list[FlowData]],
        logger: logging.Logger | None = None,
    ) -> tuple[dict[str, list[Embedding]], dict[str, list[FlowData]]]:
        """
        Aggregate the training data by averaging embeddings and reference data
        over specified time intervals.

        Args:
            data (list[Embedding]): List of Embedding objects to be aggregated.
            reference_flowdata (dict[str,list[FlowData]]): Dictionary of lists of FlowData objects
                indexed by phase
            logger (logging.Logger | None): Optional logger for logging messages.
        Returns:
            tuple: A tuple containing two dictionaries:
                - embeddings (dict[str, list[Embedding]]): Aggregated embeddings indexed by phase.
                - reference (dict[str, list[FlowData]]): Aggregated reference data indexed by phase.
        """

        self.validate()

        prepared_reference_flowdata = prepare_reference_data(
            reference_flowdata=reference_flowdata,
            align_timestamps=self.aligned_timestamps_between_phases,
            combine_to_liquid=self.combine_to_liquid,
            separator_sampling_time=self.separator_sampling_time,
        )

        embedding_timestamps = np.array([embedding.timestamp for embedding in data])
        embedding_array = np.array([embedding.embedding_data for embedding in data])
        temperature_array = np.array([embedding.temperature for embedding in data])
        embeddings_out = {}

        for phase, reference_item in prepared_reference_flowdata.items():
            reference_time = np.array(
                [reference_item[idx].timestamp for idx in range(len(reference_item))]
            )
            reference_array = np.array(
                [reference_item[idx].flowrate for idx in range(len(reference_item))]
            )

            embeddings_aggregated = []
            timestamps_aggregated = []
            reference_aggregated = []
            temperature_aggregated = []

            if logger:
                last_percentage = 0
                logger.info(
                    f"Applying aggregation to phase '{phase}' with {len(reference_time)} reference "
                    f"points and {embedding_array.shape[0]} embeddings."
                )
            last_timestamp = reference_time[0] - self.separator_sampling_time
            for reference_idx, timestamp in enumerate(reference_time.reshape(-1)):
                if (
                    self.separator_sampling_time * 0.5
                    < timestamp - last_timestamp
                    < self.separator_sampling_time * 1.5
                ):
                    embedding_section = embedding_array[
                        np.bitwise_and(
                            embedding_timestamps > last_timestamp,
                            embedding_timestamps <= timestamp,
                        )
                    ]
                    if embedding_section.shape[0] > 0:
                        agg_embedding = np.mean(embedding_section, axis=0)
                        if self.add_histogram_features:
                            histograms = self.calculate_histograms(embedding_section)
                            agg_embedding = np.concatenate(
                                (agg_embedding, histograms.flatten()), axis=0
                            )
                        embeddings_aggregated.append(agg_embedding)
                        timestamps_aggregated.append(timestamp)
                        reference_aggregated.append(reference_array[reference_idx])
                        if len(temperature_array) > 0 and temperature_array[0] is not None:
                            temperature_section = temperature_array[
                                np.bitwise_and(
                                    embedding_timestamps > last_timestamp,
                                    embedding_timestamps <= timestamp,
                                )
                            ]
                            temperature_aggregated.append(np.mean(temperature_section))
                    if logger:
                        processed_embedding_num = int(
                            np.searchsorted(embedding_timestamps, last_timestamp, side="right")
                        )
                        percentage = processed_embedding_num / embedding_array.shape[0] * 100
                        if percentage - last_percentage >= 5:  # noqa PLR2004  # update log every 5%
                            last_percentage = percentage
                            logger.info(
                                f"Aggregated {percentage:.1f}% of embeddings for phase '{phase}'."
                            )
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
                Embedding(
                    timestamp=timestamps_aggregated[idx],
                    embedding_data=embedding,
                    temperature=temperature_aggregated[idx] if temperature_aggregated else None,
                )
                for idx, embedding in enumerate(embeddings_aggregated)
            ]

        return embeddings_out, reference_flowdata

    def apply_to_flows(
        self,
        data: dict[str, list[FlowData]],
        reference_flowdata: dict[str, list[FlowData]],
        logger: logging.Logger | None = None,
    ) -> tuple[dict[str, list[FlowData]], dict[str, list[FlowData]]]:
        """
        Aggregate the test data by averaging the flowestimations based on the reference data
            timestamps
        Args:
            data (dict[str, list[FlowData]]): Dictionary of Lists FlowData objects containing
                the flow estimations indexed by their keys.
            reference_flowdata (dict[str, list[FlowData]]): Dictionary of Lists FlowData objects
                containing the reference data indexed by their keys.
        Returns:
            tuple: A tuple containing two dictionaries:
                - estimations (dict[str, list[FlowData]]): Aggregated flow estimations indexed
                    by phase
                - reference (dict[str, list[FlowData]]): Aggregated reference data indexed
                    by phase.
        """

        reference_flowdata = prepare_reference_data(
            reference_flowdata=reference_flowdata,
            align_timestamps=self.aligned_timestamps_between_phases,
            combine_to_liquid=self.combine_to_liquid,
            separator_sampling_time=self.separator_sampling_time,
        )

        aggregated_reference_flowdata = {}
        aggregated_estimations = {}
        for phase, phase_reference_item in reference_flowdata.items():
            reference_time = np.array([item.timestamp for item in phase_reference_item])
            reference_array = np.array([item.flowrate for item in phase_reference_item])
            well_ids = [item.well_id for item in phase_reference_item]
            segment_ids = [item.segment for item in phase_reference_item]

            estimation_time = np.array([item.timestamp for item in data[phase]])
            estimation_array = np.array([item.flowrate for item in data[phase]])
            outlier_array = np.array([item.outlier_score for item in data[phase]])

            estimations_aggregated = []
            timestamps_aggregated = []
            reference_aggregated = []
            outlier_scores_aggregated = []
            well_ids_aggregated = []
            segment_ids_aggregated = []

            last_timestamp = reference_time[0] - self.separator_sampling_time
            for reference_idx, timestamp in enumerate(reference_time.reshape(-1)):
                if (
                    self.separator_sampling_time * 0.5
                    < timestamp - last_timestamp
                    < self.separator_sampling_time * 1.5
                ):
                    estimation_section = estimation_array[
                        np.bitwise_and(
                            estimation_time > last_timestamp, estimation_time <= timestamp
                        )
                    ]
                    outliers_section = outlier_array[
                        np.bitwise_and(
                            estimation_time > last_timestamp, estimation_time <= timestamp
                        )
                    ]
                    if estimation_section.shape[0] > 0:
                        estimations_aggregated.append(np.mean(estimation_section, axis=0))
                        outlier_scores_aggregated.append(np.mean(outliers_section, axis=0))
                        timestamps_aggregated.append(timestamp)
                        reference_aggregated.append(reference_array[reference_idx])
                        well_ids_aggregated.append(well_ids[reference_idx])
                        segment_ids_aggregated.append(segment_ids[reference_idx])

                last_timestamp = timestamp

            aggregated_reference_flowdata[phase] = [
                FlowData(
                    phase_name=phase,
                    timestamp=timestamps_aggregated[idx],
                    flowrate=reference_aggregated[idx],
                    well_id=well_ids_aggregated[idx],
                    segment=segment_ids_aggregated[idx],
                )
                for idx in range(len(timestamps_aggregated))
            ]
            aggregated_estimations[phase] = [
                FlowData(
                    phase_name=phase,
                    timestamp=timestamps_aggregated[idx],
                    flowrate=estimations_aggregated[idx],
                    outlier_score=outlier_scores_aggregated[idx],
                )
                for idx in range(len(timestamps_aggregated))
            ]

        return aggregated_estimations, aggregated_reference_flowdata

    def apply(
        self,
        data: list[Embedding],
        aggregation_time: float,
        apply_aggregation: bool,
        logger: logging.Logger | None = None,
    ) -> list[Embedding]:
        """
        Apply aggregation to a given set of embeddings  for all phases.

        Args:
            data: List of Embedding objects to to apply preprocessing to.
            apply_aggregation: Whether to apply the aggregation over time
            aggregation_time: Time interval in seconds to use for aggregation. Embeddings will be
                averaged over these time intervals based on their timestamps.
            logger: A logger object to use for logging messages. Optional defaults to None.
        Returns:
            list[Embedding]: A new list of Embeddings with preprocessing
                applied.
        """

        self.validate()

        if apply_aggregation:
            aggregated_embeddings = self._apply_aggregation(
                embeddings=data,
                aggregation_time=aggregation_time,
                logger=logger,
            )
        else:
            aggregated_embeddings = self._add_histogram_features_to_embeddings(
                embeddings=data, logger=logger
            )
        return aggregated_embeddings

    def _add_histogram_features_to_embeddings(
        self, embeddings: list[Embedding], logger: logging.Logger | None = None
    ) -> list[Embedding]:
        """
        Add histogram features to the given embeddings based on the current histogram parameters.

        Args:
            embeddings: List of Embedding objects to add histogram features to.
            logger: A logger object to use for logging messages. Optional defaults to None.
        Returns:
            list[Embedding]: A new list of Embeddings with histogram features added.
        """

        if not self.add_histogram_features:
            return embeddings
        augmented_embeddings = []
        for idx, embedding in enumerate(embeddings):
            embedding_array = embedding.embedding_data.reshape(1, -1)
            histograms = self.calculate_histograms(embedding_array)
            hist_features = histograms.flatten()
            augmented_embedding_data = np.concatenate(
                (embedding.embedding_data, hist_features), axis=0
            )
            augmented_embeddings.append(
                Embedding(
                    timestamp=embedding.timestamp,
                    embedding_data=augmented_embedding_data,
                    source_file=embedding.source_file,
                    temperature=embedding.temperature,
                )
            )
            if logger and idx % 1000 == 0:
                logger.info(
                    f"Added histogram features to {idx / len(embeddings) * 100:.2f}% of embeddings."
                )
        return augmented_embeddings

    def _apply_aggregation(
        self,
        embeddings: list[Embedding],
        aggregation_time: float,
        logger: logging.Logger | None = None,
    ) -> list[Embedding]:
        """
        Apply the aggregation to the given embeddings in inference mode.
        This method averages the embeddings over specified time intervals and optionally
        adds histogram features.

        Args:
            embeddings: List of Embedding objects to apply aggregation to.
            aggregation_time: Time interval in seconds to use for aggregation. Embeddings will be
                averaged over these time intervals based on their timestamps.
            logger: A logger object to use for logging messages. Optional defaults to None.
        Returns:
            list[Embedding]: A new list of Embeddings with aggregation applied.
        """

        embedding_timestamps = np.array([embedding.timestamp for embedding in embeddings])
        embedding_array = np.array([embedding.embedding_data for embedding in embeddings])
        temperature_array = np.array([embedding.temperature for embedding in embeddings])

        embeddings_aggregated = []
        timestamps_aggregated = []
        temperature_aggregated = []

        last_timestamp = embedding_timestamps[0]
        if logger:
            last_percentage = 0
            logger.info(
                f"Applying aggregation to {embedding_array.shape[0]} embeddings with "
                f"aggregation time of {aggregation_time} seconds."
            )
        while last_timestamp < embedding_timestamps[-1]:
            timestamp = last_timestamp + aggregation_time
            embedding_section = embedding_array[
                np.bitwise_and(
                    embedding_timestamps >= last_timestamp,
                    embedding_timestamps < timestamp,
                )
            ]
            if embedding_section.shape[0] > 0:
                agg_embedding = np.mean(embedding_section, axis=0)
                if self.add_histogram_features:
                    histograms = self.calculate_histograms(embedding_section)
                    agg_embedding = np.concatenate((agg_embedding, histograms.flatten()), axis=0)
                embeddings_aggregated.append(agg_embedding)
                timestamps_aggregated.append(timestamp)

                if len(temperature_array) > 0 and temperature_array[0] is not None:
                    temperature_section = temperature_array[
                        np.bitwise_and(
                            embedding_timestamps >= last_timestamp,
                            embedding_timestamps < timestamp,
                        )
                    ]
                    temperature_aggregated.append(np.mean(temperature_section))
                last_timestamp = timestamp
            else:
                last_timestamp = embedding_timestamps[
                    np.searchsorted(embedding_timestamps, last_timestamp, side="right")
                ]

            if logger:
                processed_embedding_num = int(
                    np.searchsorted(embedding_timestamps, last_timestamp, side="right")
                )
                percentage = processed_embedding_num / embedding_array.shape[0] * 100
                if percentage - last_percentage >= 5:  # noqa PLR2004  # update log every 5%
                    last_percentage = percentage
                    logger.info(f"Aggregated {percentage:.1f}% of embeddings.")

        source_files_aggregated = generate_datafiles_with_timestamps(
            timestamps=timestamps_aggregated,
            storage=embeddings[0].source_file.storage,
            subdirectory=embeddings[0].source_file.filepath.parent,
            prefix="_".join(embeddings[0].source_file.filename.split("_")[:-3]),
        )

        aggregated_embeddings = [
            Embedding(
                timestamp=timestamp,
                embedding_data=embeddings_aggregated[idx],
                source_file=source_files_aggregated[idx],
                temperature=temperature_aggregated[idx] if temperature_aggregated else None,
            )
            for idx, timestamp in enumerate(timestamps_aggregated)
        ]

        return aggregated_embeddings

    def update(self, data: list[Embedding], logger: logging.Logger | None = None, **kwargs) -> None:
        """
        Update the histogram parameters based on new embedding data.
        This method updates the histogram range and bins based on the new data.

        Args:
            data: List of Embedding objects containing the embedding data to use for
                fitting.
            logger: Optional logger for logging information during the update process.

        Raises:
            ValueError: If hist_minmax_metric is not 'perc' or 'minmax'.
        """
        embeddings_array = np.array([embedding.embedding_data for embedding in data])
        new_data_cnt = len(data)

        if self.hist_minmax_metric == "perc":
            hist_min, hist_max = np.percentile(embeddings_array, [2.5, 97.5], axis=0)
        elif self.hist_minmax_metric == "minmax":
            hist_min = np.min(embeddings_array, axis=0)
            hist_max = np.max(embeddings_array, axis=0)
        else:
            raise ValueError(
                f"'hist_minmax_metric' must be either 'perc' or 'minmax'. "
                f"Got {self.hist_minmax_metric}"
            )
        self.hist_min = (
            np.min(np.array([self.hist_min, hist_min]), axis=0)
            if self.hist_bins is not None
            else hist_min
        )
        self.hist_max = (
            np.max(np.array([self.hist_max, hist_max]), axis=0)
            if self.hist_bins is not None
            else hist_max
        )

        self.hist_bins = np.linspace(self.hist_min, self.hist_max, num=self.n_hist_bins + 1, axis=0)
        self.hist_bins[0, :] = -np.inf
        self.hist_bins[-1, :] = np.inf
        self.total_data_seen = self.total_data_seen + new_data_cnt
        self.validate()

        log_msg = (
            f"{self.__class__.__name__} updated by {new_data_cnt} embeddings. "
            f"Total data seen: {self.total_data_seen}."
        )
        logger.info(log_msg) if logger else print(log_msg)

    def calculate_histograms(self, embedding_array: np.ndarray) -> np.ndarray:
        """
        Calculate histograms for the given embedding data based on the current histogram parameters.

        Args:
            embedding_array: A 2D NumPy array of shape (samples to aggregate, embedding dimensions)
                containing the embedding data.
        Returns:
            np.ndarray: A 2D NumPy array of shape (n_bins, embedding dimensions) containing the
                histogram counts for each embedding dimension.
        """

        n_samples, n_dims = embedding_array.shape
        if n_dims != self.hist_bins.shape[1]:
            raise ValueError(
                f"Embedding array has {n_dims} dimensions, but histogram bins are defined for "
                f"{self.hist_bins.shape[1]} dimensions."
            )
        if n_samples == 0:
            return np.zeros((self.n_hist_bins, n_dims))
        histograms = np.array(
            [
                (
                    np.histogram(embedding_array[:, dim_idx], bins=self.hist_bins[:, dim_idx])[0]
                    / n_samples
                )
                for dim_idx in range(embedding_array.shape[1])
            ]
        ).T
        return histograms

    def validate(self) -> bool:
        """
        Validate the aggregation parameters.

        Returns:
            bool: True if parameters are valid

        Raises:
            ValueError: if parameters are invalid
        """
        if self.hist_minmax_metric not in {"minmax", "perc"}:
            raise ValueError(
                f"hist_minmax_metric for AggregationParams "
                f"must be 'minmax' or 'perc', got {self.hist_minmax_metric}"
            )

        self._validate_hist_bins()
        self._validate_parameters()

        return True

    def _validate_parameters(self) -> None:
        """
        Validate the basic parameters using the parent class method.
        """
        if self.combine_to_liquid and not self.aligned_timestamps_between_phases:
            raise ValueError(
                "combine_to_liquid can only be True if aligned_timestamps_between_phases is "
                "also True."
            )
        if self.separator_sampling_time <= 0:
            raise ValueError("separator_sampling_time must be a positive number.")
        if self.separator_sampling_time > 24 * 60 * 60:
            raise ValueError(
                "separator_sampling_time is set to a very high value. It should be "
                "at most 86400 seconds (24 hours) to allow for meaningful aggregation."
            )

    def _validate_hist_bins(self) -> None:
        """
        Validate hist_bins parameter.

        Raises:
            ValueError: If hist_bins is invalid.
        """
        if self.add_histogram_features:
            if not isinstance(self.hist_bins, np.ndarray):
                raise ValueError("hist_bins must be a numpy ndarray.")

            if self.hist_bins.ndim != 2:  # noqa PLR2004
                raise ValueError(
                    "hist_bins must be a 2D array with shape (n_bins, embedding dimensions)."
                )


def prepare_reference_data(
    reference_flowdata: dict[str, list[FlowData]],
    separator_sampling_time: float,
    align_timestamps: bool,
    combine_to_liquid: bool,
) -> dict[str, list[FlowData]]:
    """
    Prepare the reference flow data by optionally aligning timestamps between phases and combining
    water and oil phases into a single liquid phase.
    Args:
        reference_flowdata (dict[str, list[FlowData]]): Dictionary of lists of FlowData objects
            indexed by phase.
        align_timestamps (bool): Whether to align timestamps between phases by interpolating
            reference data.
        combine_to_liquid (bool): Whether to combine water and oil phases into a single liquid
            phase. Only applicable if align_timestamps is True.
    Returns:
        dict[str, list[FlowData]]: Prepared reference flow data indexed by phase.

    """
    if align_timestamps:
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
                    well_id=reference_flowdata["water"][idx].well_id,
                )
                for idx in range(len(reference_flowdata["water"]))
            ]
            del reference_flowdata["water"]
            del reference_flowdata["oil"]

    return reference_flowdata
