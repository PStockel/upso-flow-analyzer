"""Assets of benchmark model pipeline"""

from dagster import AssetExecutionContext, asset

from sandbox.benchmarking_fingerprint.configs import (
    ModelBenchmarkingConfig,
)
from sandbox.benchmarking_fingerprint.ops.model_benchmark import (
    check_timestamp_alignment,
    correlation_benchmark,
    get_cluster_score,
    get_info_centroid_score,
    get_stepsize_score,
    load_evaluation_results,
    save_benchmark_results,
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
    references_loaded,
    embeddings_aggregated_train,
    references_aggregated_train,
):
    """
    Evaluates the quality of the fingerprint as of described in the Loop document under
    Flow Performance Analytics - Documentation of Frameworks/Work packages / Fingerprint.

    Args:
        context: The execution context for logging.
        embeddings_loaded: Loaded embedding assets
        references_loaded: Loaded reference assets
        embeddings_aggregated_train: Aggregated embedding assets
            from autocalibration_train group
        references_aggregated_train: Aggregated references assets
            from autocalibration_train group
    """

    # Check whether timestamps of embeddings_loaded and references_loaded are matching
    if not check_timestamp_alignment(
        embeddings=embeddings_loaded,
        references=references_loaded,
        allowed_delta=config.allowed_delta,
    ):
        raise Exception("Wrong time alignment")

    # Check the relative consecutive stepsize relative to variance of data
    stepsize_score = get_stepsize_score(embeddings_loaded)

    cluster_score = get_cluster_score(embeddings_loaded, references_loaded)

    info_centroid_score = get_info_centroid_score(
        embeddings_loaded, standardize=config.standardize_pca
    )

    # Add correlation with reference
    correlation_dict = correlation_benchmark(
        context.log, embeddings_aggregated_train, references_aggregated_train
    )

    evaluation_results = load_evaluation_results(
        data_storage=context.resources.output_storage,
        logger=context.log,
    )

    benchmark_results = {
        "stepsize_score": stepsize_score,
        "cluster_score": cluster_score,
        "info_centroid_score": info_centroid_score,
        "correlation_dict": correlation_dict,
        "evaluation_results": evaluation_results,
    }

    save_benchmark_results(
        benchmark_results=benchmark_results,
        data_storage=context.resources.output_storage,
        subdir=context.job_name,
        logger=context.log,
    )

    context.log.info("Benchmarking finished")
