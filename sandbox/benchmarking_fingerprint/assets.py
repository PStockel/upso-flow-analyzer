"""Assets of benchmark model pipeline"""

from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.autocalibration.configs import AggregationConfig
from flowanalyzer.autocalibration.ops.aggregation import aggregate_embeddings_to_reference
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from sandbox.benchmarking_fingerprint.configs import (
    ModelBenchmarkingConfig,
)
from sandbox.benchmarking_fingerprint.ops.model_benchmark import (
    check_timestamp_alignment,
    correlation_benchmark,
    get_cluster_score,
    get_info_centroid_score,
    get_stepsize_score,
    load_evaluation_metrics,
    save_benchmark_results,
)
from sandbox.benchmarking_fingerprint.ops.visualize import visualize_benchmark_results


@multi_asset(
    group_name="aggregation_with_reference",
    outs={
        "ac_embeddings_aggregated_with_reference": AssetOut(),
        "ac_references_aggregated_to_embeddings": AssetOut(),
    },
)
def ac_aggregate_embeddings_with_reference(
    context: AssetExecutionContext,
    embeddings_loaded: list[Embedding],
    ac_embedding_references_filtered: dict[str, list[FlowData]],
    config: AggregationConfig,
):
    """Asset to aggregate the embeddings and according to the reference data timestamps."""

    context.log.info(
        f"Aggregating {len(embeddings_loaded)} embeddings and "
        f" {len(ac_embedding_references_filtered)} reference data items."
    )

    embeddings_aggregated_with_reference, references_aggregated_to_embeddings = (
        aggregate_embeddings_to_reference(
            embeddings=embeddings_loaded,
            reference_flowdata=ac_embedding_references_filtered,
            separator_sampling_time=config.separator_sampling_time,
            aligned_timestamps_between_phases=config.aligned_timestamps_between_phases,
            combine_to_liquid=config.combine_to_liquid,
        )
    )

    yield Output(
        embeddings_aggregated_with_reference, output_name="ac_embeddings_aggregated_with_reference"
    )
    yield Output(
        references_aggregated_to_embeddings, output_name="ac_references_aggregated_to_embeddings"
    )


# Implement ground truth downstream comparison
@asset(
    description="Analysis of the fingerprint quality",
    required_resource_keys={"output_storage"},
    group_name="model_benchmark",
)
def model_benchmark(  # noqa: PLR0913
    context: AssetExecutionContext,
    config: ModelBenchmarkingConfig,
    embeddings_loaded,
    ac_embedding_references_filtered,
    ac_embeddings_aggregated_with_reference,
    ac_references_aggregated_to_embeddings,
):
    """
    Evaluates the quality of the fingerprint as of described in the Loop document under
    Flow Performance Analytics - Documentation of Frameworks/Work packages / Fingerprint.

    Args:
        context: The execution context for logging.
        embeddings_loaded: Loaded embedding assets
        ac_embedding_references_filtered: Loaded reference assets
        embeddings_aggregated_train: Aggregated embedding assets
            from autocalibration_train group
        references_aggregated_train: Aggregated references assets
            from autocalibration_train group
    """

    # Check whether timestamps of ac_load_embeddings and ac_embedding_references are matching
    if not check_timestamp_alignment(
        embeddings=embeddings_loaded,
        references=ac_embedding_references_filtered,
        allowed_delta=config.allowed_delta,
    ):
        raise Exception(
            f"Time domain mismatch. Check if embeddings and reference time "
            f"domains are within allowed {config.allowed_delta=}s."
        )

    # Check the relative consecutive stepsize relative to variance of data
    stepsize_score = get_stepsize_score(embeddings_loaded)
    context.log.info(f"Subsequent embedding distance compared to mean variance: {stepsize_score}.")

    cluster_score, embedding_labels, reference_labels = get_cluster_score(
        embeddings_loaded, ac_embedding_references_filtered
    )
    context.log.info(f"Number of clusters in embedding and reference: {cluster_score}.")

    transformed_embeddings, explained_var_ratio, weighted_sum = get_info_centroid_score(
        embeddings=embeddings_loaded, standardize=config.standardize_pca
    )
    context.log.info(f"Centroid number of PCA components: {weighted_sum}.")

    # Add correlation with reference
    correlation_dict = correlation_benchmark(
        context.log, ac_embeddings_aggregated_with_reference, ac_references_aggregated_to_embeddings
    )
    context.log.info(f"Correlation between embeddings and references: {correlation_dict}.")

    evaluation_results = load_evaluation_metrics(
        data_storage=context.resources.output_storage,
        logger=context.log,
    )
    context.log.info(f"Downstream task (autocalibration) results: {evaluation_results}.")

    benchmark_results = {
        "stepsize_score": stepsize_score,
        "cluster_score": cluster_score,
        "info_centroid_score": weighted_sum,
        "corr_emb_ref": correlation_dict,
        "corr_flow_ref": evaluation_results,
    }

    visualize_benchmark_results(
        benchmark_results=benchmark_results,
        transformed_embeddings=transformed_embeddings,
        embedding_labels=embedding_labels,
        explained_var_ratio=explained_var_ratio,
        weighted_sum=weighted_sum,
        references=ac_embedding_references_filtered,
        data_storage=context.resources.output_storage,
        subdir=context.job_name,
        logger=context.log,
    )

    save_benchmark_results(
        benchmark_results=benchmark_results,
        data_storage=context.resources.output_storage,
        subdir=context.job_name,
        logger=context.log,
    )

    context.log.info("Benchmarking finished")
