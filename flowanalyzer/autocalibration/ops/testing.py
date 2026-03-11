"""Ops for autocalibration testing and evaluation pipeline.

This module contains ops specifically for testing and evaluating trained autocalibration
models against reference data. These ops aggregate flow estimations to match reference
timestamps and compute evaluation metrics.
"""

from dagster import OpExecutionContext, Out, op
from flowanalyzer.autocalibration.configs import EvaluationConfig
from flowanalyzer.autocalibration.core.aggregation import AggregationParams
from flowanalyzer.autocalibration.core.evaluation import (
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
from flowanalyzer.versioning.utils import load_parameters_from_run


@op(
    required_resource_keys={"output_storage"},
    out={"evaluation_flows": Out(), "evaluation_references": Out()},
)
def aggregate_flowdata_with_reference_op(
    context: OpExecutionContext,
    flow_estimations: dict[str, list[FlowData]],
    embedding_references: dict[str, list[FlowData]],
    autocalibration_model: AbstractAutoCalibrationModel,
) -> tuple[dict[str, list[FlowData]], dict[str, list[FlowData]]]:
    """Aggregate flow estimations and references for evaluation.

    This op loads aggregation parameters from the trained model and uses them to
    aggregate estimated flows to match reference data timestamps. This enables
    proper comparison for model evaluation.

    Args:
        context: Op execution context providing resources and logging.
        flow_estimations: Estimated flows from model indexed by phase.
        embedding_references: Reference flow measurements indexed by phase.
        autocalibration_model: The trained autocalibration model.

    Returns:
        Tuple of (evaluation_flows, evaluation_references):
        - evaluation_flows: Aggregated flow estimations indexed by phase
        - evaluation_references: Aggregated reference measurements indexed by phase

    Raises:
        ValueError: If inputs are empty.
    """
    if not flow_estimations:
        raise ValueError("No flow estimations provided for aggregation.")
    if not embedding_references:
        raise ValueError("No reference data provided for aggregation.")

    # Load aggregation parameters from model run
    aggregation_parameters: AggregationParams = load_parameters_from_run(
        parameters_class=AggregationParams,
        run_id=autocalibration_model.run_id,
        subdir="",
        logger=context.log,
    )

    context.log.info(
        f"Aggregating {sum(len(v) for v in flow_estimations.values())} flow estimations "
        f"and {sum(len(v) for v in embedding_references.values())} reference data items."
    )

    # Use the apply_to_flows method
    flow_estimations_aggregated, references_aggregated = aggregation_parameters.apply_to_flows(
        data=flow_estimations,
        reference_flowdata=embedding_references,
        logger=context.log,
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

    evaluated_estimations_train, evaluated_estimations_test = evaluate_estimations(
        flowdata_estimations=evaluation_flows,
        flowdata_references=evaluation_references,
        train_test_separation_date=config.train_test_separation_date,
        logger=context.log,
    )

    save_evaluation_results(
        flowdata_estimations=evaluation_flows,
        flowdata_references=evaluation_references,
        evaluation_results_train=evaluated_estimations_train,
        evaluation_results_test=evaluated_estimations_test,
        data_storage=context.resources.output_storage,
        jobname=context.run.job_name,
        logger=context.log,
    )

    log_dagster_run_config(config=get_run_config(context))
    log_model_to_eval_run(model_run_id=autocalibration_model.run_id)
    log_eval_run_to_model(model_run_id=autocalibration_model.run_id)

    context.log.info("Autocalibration model evaluation completed successfully.")
