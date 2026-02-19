"""Module for Autocalibration evaluation (used in model test pipeline)"""

from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset
from flowanalyzer.autocalibration.configs import EvaluationConfig
from flowanalyzer.autocalibration.ops.aggregation import AggregationParams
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
from flowanalyzer.versioning.utils import load_parameters_from_run


@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="autocalibration_eval",
)
def ac_evaluation_results(
    context: AssetExecutionContext,
    ac_evaluation_flows: dict[str, list[FlowData]],
    ac_evaluation_references: dict[str, list[FlowData]],
    ac_loaded_model: AbstractAutoCalibrationModel,
    config: EvaluationConfig,
):
    """Asset to evaluate estimation results."""

    evaluated_estimations_train, evaluated_estimations_test = evaluate_estimations(
        flowdata_estimations=ac_evaluation_flows,
        flowdata_references=ac_evaluation_references,
        train_test_separation_date=config.train_test_separation_date,
        logger=context.log,
    )

    save_evaluation_results(
        flowdata_estimations=ac_evaluation_flows,
        flowdata_references=ac_evaluation_references,
        evaluation_results_train=evaluated_estimations_train,
        evaluation_results_test=evaluated_estimations_test,
        data_storage=context.resources.output_storage,
        jobname=context.job_name,
        logger=context.log,
    )
    log_dagster_run_config(config=get_run_config(context))

    log_model_to_eval_run(model_run_id=ac_loaded_model.run_id)
    log_eval_run_to_model(model_run_id=ac_loaded_model.run_id)


@multi_asset(
    group_name="autocalibration_eval",
    outs={"ac_evaluation_flows": AssetOut(), "ac_evaluation_references": AssetOut()},
)
def ac_aggregate_flowdata_with_reference(
    context: AssetExecutionContext,
    ac_flow_estimations: dict[str, list[FlowData]],
    ac_embedding_references_filtered: dict[str, list[FlowData]],
    ac_loaded_model: AbstractAutoCalibrationModel,
):
    """Asset to aggregate the estimated flows to match with the reference data timestamps."""

    aggregation_parameters: AggregationParams = load_parameters_from_run(
        parameters_class=AggregationParams,
        run_id=ac_loaded_model.run_id,
        subdir="",
        logger=context.log,
    )

    (flow_estimations_aggregated, references_aggregated) = aggregation_parameters.apply_to_flows(
        data=ac_flow_estimations,
        reference_flowdata=ac_embedding_references_filtered,
        logger=context.log,
    )
    context.log.info(
        f"Aggregated {len(ac_flow_estimations)} flow estimations and "
        f"{len(ac_embedding_references_filtered)} reference data items.",
    )

    yield Output(flow_estimations_aggregated, output_name="ac_evaluation_flows")
    yield Output(references_aggregated, output_name="ac_evaluation_references")
