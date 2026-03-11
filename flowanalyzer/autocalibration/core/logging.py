"""Logging utilities for the autocalibration process."""

import mlflow

from flowanalyzer.autocalibration.core.aggregation import AggregationParams
from flowanalyzer.data.sensor.embedding import Embedding


def log_feature_indices(
    embedding: Embedding,
    aggregation_parameters: AggregationParams,
    measurement_names: list[str],
    feature_indices: dict[str, list[int]],
    correlation_factors: dict[str, list[float]],
) -> None:
    """
    Log the feature indices selected by preprocessing for each phase,
    along with the corresponding measurement names and histogram bin information if applicable.

    Args:
        embedding: Example Embedding instance containing the embedding data.
        aggregation_parameters: The AggregationParams instance containing information about
            histogram features.
        measurement_names: List of measurement names corresponding to the embedding dimensions.
        feature_indices: Dictionary mapping each phase to the list of selected feature indices.
        correlation_factors: Dictionary mapping each phase to the list of correlation factors for
            the selected features.
    """

    if aggregation_parameters.hist_bins is None:
        raise ValueError(
            "log_feature_indices requires 'aggregation_parameters.hist_bins' to be defined."
        )
    input_embed_dims = embedding.embedding_data.shape[0]
    if aggregation_parameters.add_histogram_features:
        n_hist_bins = aggregation_parameters.n_hist_bins
        input_embed_dims = embedding.embedding_data.shape[0] // (n_hist_bins + 1)

    # Embedding with 16 measurements and 512 embedding without histogram:
    # [emb_meas1_dim1, emb_meas1_dim2,..., emb_meas1_dim512,
    #  emb_meas2_dim1, emb_meas2_dim2,..., emb_meas1_dim512,
    #  ...
    #  emb_meas16_dim1, emb_meas16_dim2,..., emb_meas16_dim512]

    # Embedding with 16 measurements and 512 embedding with histogram and 4 bins:
    # [emb_meas1_dim1_mean, emb_meas1_dim2_mean,..., emb_meas1_dim512_mean,
    #  ...
    #  emb_meas16_dim1_mean, emb_meas16_dim2_mean,..., emb_meas16_dim512_mean,
    #  emb_meas1_dim1_histbin1, emb_meas1_dim2_histbin1,..., emb_meas1_dim512_histbin1,
    #  ...
    #  emb_meas16_dim1_histbin1, emb_meas16_dim2_histbin1,..., emb_meas16_dim512_histbin1,
    # ...
    # ...
    # ...
    #  emb_meas1_dim1_histbin4, emb_meas1_dim2_histbin4,..., emb_meas1_dim512_histbin4,
    #  ...
    #  emb_meas16_dim1_histbin4, emb_meas16_dim2_histbin4,..., emb_meas16_dim512_histbin4,]

    number_of_measurement = len(measurement_names)

    for phase, indices in feature_indices.items():
        feature_str_list = []
        for idx_in_embedding, corr_factor in zip(indices, correlation_factors[phase]):
            dims_per_measurement = input_embed_dims // number_of_measurement

            measurement_idx = (idx_in_embedding % (input_embed_dims)) // dims_per_measurement
            feature_str = (
                f"Idx: {idx_in_embedding}, Corr: "
                f"{corr_factor:.3f}, "
                f"Measurement: {measurement_names[measurement_idx]}"
            )
            if aggregation_parameters.add_histogram_features:
                # if histogram bins are used, the histogram information is concatenated to the
                # embedding dimensions, meaning the embeddings have then
                # the shape (n_hist_bins+1)*input_embed_dims
                bin_idx = idx_in_embedding // (input_embed_dims)
                if bin_idx > 0:
                    feature_str += f", Histogram bin: {bin_idx - 1}"
                else:
                    feature_str += ", Aggregated mean"
            feature_str_list.append(feature_str)
        mlflow.log_param(f"preprocessing_feature_indices_{phase}", feature_str_list)
