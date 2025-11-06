"""Asset and job definitions for the flowanalyzer"""

from dagster import AssetSelection, Definitions, define_asset_job

from flowanalyzer.autocalibration.assets import (
    ac_embedding_references,
    ac_load_embeddings,
    embeddings_per_phase,
)
from flowanalyzer.autocalibration.assets_eval import ac_evaluation_results
from flowanalyzer.autocalibration.assets_inference import (
    ac_embeddings_normalized,
    ac_embeddings_preprocessed,
    ac_flow_estimations,
)
from flowanalyzer.autocalibration.assets_train import (
    ac_model,
    ac_preprocess_embeddings_train,
    ac_train_normalization,
)
from flowanalyzer.automation.sensors import (
    run_canceled_sensor,
    run_failure_sensor,
    run_success_sensor,
)
from flowanalyzer.data.assets import (
    data_aggregated_with_reference,
    data_aggregated_without_reference,
    reference_raw,
)
from flowanalyzer.fingerprint.assets import (
    emat_sensor_embeddings,
    emat_sensor_embeddings_postprocessed,
    encoder_training,
    fp_load_bscans,
    postprocessing_parameters,
)
from flowanalyzer.preprocess_emat.assets import (
    emat_sensor_data_cleaned,
    emat_sensor_data_normalized,
    emat_sensor_data_sampled,
    normalization_parameters,
)
from flowanalyzer.preprocess_reference.assets import (
    reference_filtered,
    reference_flow_calculated,
    reference_grouped,
    reference_output,
    reference_standardized,
)
from flowanalyzer.resources import (
    empty_processed,
    input_storage,
    model_storage,
    output_storage,
    reference_output_storage,
    reference_storage,
    set_configuration,
)
from flowanalyzer.utils.filenames import Jobnames
from sandbox.benchmarking_fingerprint.assets import model_benchmark

job_model_benchmarking = define_asset_job(
    name=Jobnames.model_benchmark,
    selection=AssetSelection.groups(
        "load_embeddings",
        "load_references",
        "aggregation_with_reference",
        "model_benchmark",
    ),
)


def get_job_list():
    """returns a list of all jobs"""

    return [
        job_model_benchmarking,
    ]


def get_resources():
    """returns a list of all resources"""
    return {
        "input_storage": input_storage,
        "output_storage": output_storage,
        "reference_storage": reference_storage,
        "reference_output_storage": reference_output_storage,
        "model_storage": model_storage,
        "set_configuration": set_configuration,
        "empty_processed": empty_processed,
    }


def get_assets_list():
    """returns a list of all assets"""

    return [
        fp_load_bscans,
        emat_sensor_data_cleaned,
        emat_sensor_data_sampled,
        emat_sensor_data_normalized,
        normalization_parameters,
        encoder_training,
        emat_sensor_embeddings,
        emat_sensor_embeddings_postprocessed,
        postprocessing_parameters,
        ac_load_embeddings,
        ac_embedding_references,
        data_aggregated_with_reference,
        data_aggregated_without_reference,
        embeddings_per_phase,
        ac_embeddings_preprocessed,
        ac_preprocess_embeddings_train,
        ac_embeddings_normalized,
        ac_train_normalization,
        ac_model,
        ac_flow_estimations,
        ac_evaluation_results,
        reference_raw,
        reference_standardized,
        reference_filtered,
        reference_flow_calculated,
        reference_grouped,
        reference_output,
        model_benchmark,
    ]


def get_sensors_list():
    """returns a list of all sensors"""

    return [
        run_canceled_sensor,
        run_failure_sensor,
        run_success_sensor,
    ]


defs = Definitions(
    assets=get_assets_list(),
    resources=get_resources(),
    jobs=get_job_list(),
    sensors=get_sensors_list(),
)
