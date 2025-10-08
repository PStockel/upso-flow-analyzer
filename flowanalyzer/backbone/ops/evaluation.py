"""Module for evaluating embeddings against reference flowrate data in the backbone training."""

from logging import Logger

import mlflow
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import pearsonr

from flowanalyzer.autocalibration.ops.aggregation import aggregate_embeddings_to_reference
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding


def evaluate_embeddings(
    embeddings: list[Embedding], references: dict[str, list[FlowData]], logger: Logger
) -> None:
    """
    Evaluates the quality of embeddings by calculating the Pearson correlation
    coefficient between each dimension of the embeddings and the flowrate from
    the reference data.

    Args:
        embeddings (list[Embedding]): List of Embedding objects to evaluate.
        references (dict[str,list[FlowData]]): Dictionary with FlowData for different phases.
        logger (Logger): Logger for logging information.
    """

    # Extract flowrate information from reference data
    embeddings_aggregated_with_reference, references_aggregated_with_reference = (
        aggregate_embeddings_to_reference(
            embeddings=embeddings,
            reference_flowdata=references,
            separator_sampling_time=900,  # 15 minutes
            aligned_timestamps_between_phases=True,
            combine_to_liquid=False,
        )
    )

    pval_threshold = 0.05
    correlation_dict = {}

    for phase, phase_reference in references_aggregated_with_reference.items():
        embeddings_array = np.array(
            [emb.embedding_data for emb in embeddings_aggregated_with_reference[phase]]
        )
        correlation_dict[phase] = {"corr": [], "pval": []}
        flowrates = np.array([ref.flowrate for ref in phase_reference])
        for idx in range(embeddings_array.shape[1]):
            corr, pval = pearsonr(flowrates, embeddings_array[:, idx])
            correlation_dict[phase]["pval"].append(pval)
            if pval > pval_threshold:
                correlation_dict[phase]["corr"].append(0)
            else:
                correlation_dict[phase]["corr"].append(corr)

    correlation_dataframe = pd.DataFrame.from_dict(
        {phase: correlation_dict[phase]["corr"] for phase in correlation_dict}
    )
    mlflow.log_table(data=correlation_dataframe, artifact_file="embedding_correlation.json")

    for phase in correlation_dict:
        data = np.array(correlation_dict[phase]["corr"])
        fig, ax = plt.subplots()
        ax.plot(data)
        ax.set_title(f"Embedding Correlation - {phase}")
        ax.set_xlabel("Embedding Dimension")
        ax.set_ylabel("Correlation Coefficient")

        mlflow.log_figure(fig, artifact_file=f"embedding_correlation_{phase}.png")
        plt.close(fig)
