"""Assets of benchmark model pipeline"""

from dagster import AssetExecutionContext, asset

from flowanalyzer.benchmarking.configs import ModelBenchmarkingConfig
from flowanalyzer.benchmarking.ops.model_benchmark import (
    check_timestamp_alignment,
    cluster_benchmark,
    trajectory_benchmark,
)


@asset(description="Analysis of the fingerprint quality", group_name="model_benchmark")
def model_benchmark(
    context: AssetExecutionContext,
    config: ModelBenchmarkingConfig,
    embeddings_loaded,
    references_loaded,
):
    """
    Evaluates the quality of the fingerprint as of described in the Loop document under
    Flow Performance Analytics - Documentation of Frameworks/Work packages / Fingerprint.

    Args:
        context: The execution context for logging.
    """

    if not check_timestamp_alignment(embeddings_loaded, references_loaded):
        raise Exception("Wrong time alignment")

    trajectory = trajectory_benchmark(embeddings_loaded)
    print(f"Trajectory score: {trajectory}")

    num_clusters_embedding, num_clusters_water, num_clusters_oil, num_clusters_gas = (
        cluster_benchmark(embeddings_loaded, references_loaded)
    )
    print(
        f"res: {num_clusters_embedding}/{num_clusters_water}/{num_clusters_oil}/{num_clusters_gas}"
    )

    context.log.info("Benchmarking finished")
