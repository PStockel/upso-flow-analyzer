"""Logging utilities for the autocalibration process."""

import mlflow

from flowanalyzer.data.sensor.embedding import Embedding


def log_feature_indices(
    embedding: Embedding,
    measurement_names: list[str],
    feature_indices: dict[str, list[int]],
    correlation_factors: dict[str, list[float]],
) -> None:
    """
    Log the feature indices selected by preprocessing for each phase,
    along with the corresponding measurement names and histogram bin information if applicable.

    Args:
        embedding: Example Embedding instance containing the embedding data.
        measurement_names: List of measurement names corresponding to the embedding dimensions.
        feature_indices: Dictionary mapping each phase to the list of selected feature indices.
        correlation_factors: Dictionary mapping each phase to the list of correlation factors for
            the selected features.
    """

    input_embed_dims = embedding.embedding_data_len
    human_generated_feature_dims = (
        embedding.feature_data_len if embedding.feature_data_len is not None else 0
    )
    temperature_dims = (
        1 if embedding.add_temperature_to_embedding and embedding.temperature is not None else 0
    )

    combined_embed_dims = input_embed_dims + human_generated_feature_dims + temperature_dims

    # number of selected timeslots/shots from profile, measurement names is set to "combined" if
    # the auto encoder combines all selected timeslots directly
    number_of_measurements = len(measurement_names)

    # embedding dimensions per shot in profile
    dims_per_measurement = input_embed_dims // number_of_measurements

    for phase, indices in feature_indices.items():
        feature_str_list = []
        for idx, corr_factor in zip(indices, correlation_factors[phase]):
            idx_in_combined_embedding = idx % (combined_embed_dims)
            if (
                input_embed_dims + human_generated_feature_dims
                > idx_in_combined_embedding
                >= input_embed_dims
            ):
                # if the index is in the feature dimensions, we log it as feature
                feature_idx = idx_in_combined_embedding - input_embed_dims
                feature_str = (
                    f"Idx: {idx}, Corr: {corr_factor:.3f}, {feature_idx}th Human generated feature "
                )
            elif idx_in_combined_embedding >= input_embed_dims + human_generated_feature_dims:
                # if the index is in the temperature dimension, we log it as temperature
                feature_str = f"Idx: {idx}, Corr: {corr_factor:.3f}, Temperature "
            elif idx_in_combined_embedding < input_embed_dims:
                # if the index is in the embedding dimensions, we log the corresponding measurement
                # name and histogram bin information if applicable
                measurement_idx = idx_in_combined_embedding // dims_per_measurement
                feature_str = (
                    f"Idx: {idx}, Corr: "
                    f"{corr_factor:.3f}, "
                    f"Measurement: {measurement_names[measurement_idx]}"
                )
            if embedding.hist_bins is not None:
                # if histogram bins are used, the histogram information is concatenated to the
                # embedding dimensions, meaning the embeddings have then
                # the shape (n_hist_bins+1)*input_embed_dims
                bin_idx = idx // combined_embed_dims
                if bin_idx > embedding.hist_bins:
                    raise ValueError(
                        f"Bin index {bin_idx} exceeds the number of histogram "
                        f"bins {embedding.hist_bins}"
                    )
                elif bin_idx > 0:
                    feature_str += f", Histogram bin: {bin_idx - 1}"
                else:
                    feature_str += ", Aggregated mean"
            feature_str_list.append(feature_str)
        mlflow.log_param(f"preprocessing_feature_indices_{phase}", feature_str_list)
