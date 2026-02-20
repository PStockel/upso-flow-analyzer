"""Ops for autocalibration testing and evaluation pipeline.

This module contains ops specifically for testing and evaluating trained autocalibration
models against reference data. These ops aggregate flow estimations to match reference
timestamps and compute evaluation metrics.
"""

from dagster import OpExecutionContext, Out, op
from flowanalyzer.autocalibration.configs import AggregationTestConfig, EvaluationConfig
from flowanalyzer.autocalibration.ops.aggregation import aggregate_flowdata_to_reference
from flowanalyzer.autocalibration.ops.evaluation import (
    evaluate_estimations,
    save_evaluation_results,
)
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.model.versioning import (
    log_dagster_run_config,
    log_eval_run_to_model,
    log_model_to_eval_run,
)
from flowanalyzer.utils.dagsterutils import get_run_config


@op(
    required_resource_keys={"output_storage"},
    out={"evaluation_flows": Out(), "evaluation_references": Out()},
)
def aggregate_flowdata_with_reference_op(
    context: OpExecutionContext,
    flow_estimations: dict[str, list[FlowData]],
    embedding_references: dict[str, list[FlowData]],
    autocalibration_model: AbstractAutoCalibrationModel,
    config: AggregationTestConfig,
) -> tuple[dict[str, list[FlowData]], dict[str, list[FlowData]]]:
    """Aggregate flow estimations and references for evaluation.

    This op aggregates estimated flows to match reference data timestamps, enabling
    proper comparison for model evaluation. Handles liquid phase combination and
    timestamp alignment based on the trained model's configuration.

    Args:
        context: Op execution context providing resources and logging.
        flow_estimations: Estimated flows from model indexed by phase.
        embedding_references: Reference flow measurements indexed by phase.
        autocalibration_model: The trained autocalibration model.
        config: Aggregation configuration specifying time windows and alignment.

    Returns:
        Tuple of (evaluation_flows, evaluation_references):
        - evaluation_flows: Aggregated flow estimations indexed by phase
        - evaluation_references: Aggregated reference measurements indexed by phase

    Raises:
        ValueError: If inputs are empty or mismatched.
    """
    if not flow_estimations:
        raise ValueError("No flow estimations provided for aggregation.")
    if not embedding_references:
        raise ValueError("No reference data provided for aggregation.")

    # Determine liquid combination and timestamp alignment based on model
    if "liquid" in autocalibration_model.flow_phases:
        combine_to_liquid = True
        if not config.aligned_timestamps_between_phases:
            context.log.info(
                "For combining to liquid phase, timestamps must be aligned. "
                "Overriding aligned_timestamps_between_phases to True."
            )
        aligned_timestamps = True
    else:
        combine_to_liquid = False
        aligned_timestamps = config.aligned_timestamps_between_phases

    context.log.info(
        f"Aggregating {sum(len(v) for v in flow_estimations.values())} flow estimations "
        f"and {sum(len(v) for v in embedding_references.values())} reference data items."
    )

    flow_estimations_aggregated, references_aggregated = aggregate_flowdata_to_reference(
        estimations=flow_estimations,
        reference_flowdata=embedding_references,
        separator_sampling_time=config.separator_sampling_time,
        aligned_timestamps_between_phases=aligned_timestamps,
        combine_to_liquid=combine_to_liquid,
    )

    context.log.info(
        f"Aggregation complete. Resulted in "
        f"{sum(len(v) for v in flow_estimations_aggregated.values())} "
        f"aggregated estimations across {len(flow_estimations_aggregated)} phases."
    )

    return flow_estimations_aggregated, references_aggregated


@op(required_resource_keys={"output_storage", "mlflow_resource"})
def evaluate_autocalibration_op(
    context: OpExecutionContext,
    evaluation_flows: dict[str, list[FlowData]],
    evaluation_references: dict[str, list[FlowData]],
    autocalibration_model: AbstractAutoCalibrationModel,
    config: EvaluationConfig,
) -> None:
    """Evaluate autocalibration model performance and log results.

    This op evaluates the model by comparing aggregated flow estimations against
    reference measurements. It splits data into train/test sets, computes metrics
    (RMS, correlation), logs results to MLflow, and saves evaluation artifacts.

    Args:
        context: Op execution context providing resources and logging.
        evaluation_flows: Aggregated flow estimations indexed by phase.
        evaluation_references: Aggregated reference measurements indexed by phase.
        autocalibration_model: The trained autocalibration model.
        config: Evaluation configuration including train/test split date.

    Raises:
        ValueError: If inputs are empty or mismatched.
    """
    if not evaluation_flows:
        raise ValueError("No evaluation flows provided.")
    if not evaluation_references:
        raise ValueError("No evaluation references provided.")

    context.log.info(
        f"Evaluating autocalibration model with train/test split at "
        f"{config.train_test_separation_date}"
    )

    # Evaluate estimations and compute metrics
    evaluated_estimations_train, evaluated_estimations_test = evaluate_estimations(
        flowdata_estimations=evaluation_flows,
        flowdata_references=evaluation_references,
        train_test_separation_date=config.train_test_separation_date,
        logger=context.log,
    )

    # Save evaluation results to storage
    save_evaluation_results(
        flowdata_estimations=evaluation_flows,
        flowdata_references=evaluation_references,
        evaluation_results_train=evaluated_estimations_train,
        evaluation_results_test=evaluated_estimations_test,
        data_storage=context.resources.output_storage,
        jobname=context.run.job_name,
        logger=context.log,
    )

    # Log configuration and link evaluation run to model
    log_dagster_run_config(config=get_run_config(context))
    log_model_to_eval_run(model_run_id=autocalibration_model.run_id)
    log_eval_run_to_model(model_run_id=autocalibration_model.run_id)

    context.log.info("Autocalibration model evaluation completed successfully.")
