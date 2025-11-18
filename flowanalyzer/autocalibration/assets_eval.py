"""Module for Autocalibration evaluation (used in model test pipeline)"""

from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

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
def ac_aggegate_flowdata_with_reference(
    context: AssetExecutionContext,
    ac_flow_estimations: dict[str, list[FlowData]],
    ac_embedding_references: dict[str, list[FlowData]],
    ac_loaded_model: AbstractAutoCalibrationModel,
    config: AggregationTestConfig,
):
    """Asset to aggregate the estimated flows to match with the reference data timestamps."""

    if ac_loaded_model.aggregation:
        aggregation_dict = ac_loaded_model.aggregation
    else:
        error_msg = (
            "Flow data could not be aggregated, as no aggregation dictionary found in "
            "autocalibration model."
        )
        context.log.error(error_msg)
        raise AttributeError(error_msg)

    if aggregation_dict["combine_to_liquid"]:
        aligned_timestamps = True
        context.log.info(" For combining to liquid phase, timestamps have to be aligned.")
    else:
        aligned_timestamps = config.aligned_timestamps_between_phases

    flow_estimations_aggregated, references_aggregated = aggregate_flowdata_to_reference(
        estimations=ac_flow_estimations,
        reference_flowdata=ac_embedding_references,
        separator_sampling_time=config.separator_sampling_time,
        aligned_timestamps_between_phases=aligned_timestamps,
        combine_to_liquid=aggregation_dict["combine_to_liquid"],
    )
    context.log.info(
        f"Aggregated {len(ac_flow_estimations)} flow estimations and "
        f"{len(ac_embedding_references)} reference data items.",
    )

    yield Output(flow_estimations_aggregated, output_name="ac_evaluation_flows")
    yield Output(references_aggregated, output_name="ac_evaluation_references")
