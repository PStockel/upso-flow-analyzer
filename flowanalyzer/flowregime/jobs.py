"""Dagster job definitions for flow regime and flow feature workflows."""

from dagster import job
from flowanalyzer.flowregime.ops.estimation import (
    collect_datahandler_files_op,
    extract_direct_signal_magnitudes_op,
)
from flowanalyzer.flowregime.ops.fitting import fit_flowfeature_model_op
from flowanalyzer.flowregime.ops.inference import (
    load_flowfeature_model_op,
    predict_flowfeatures_op,
)
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.flowregime_estimation_ops,
    description="Job to estimate flow regime from datahandler results.",
)
def job_flowregime_estimation_ops():
    """Estimate flow regime from datahandler output files.

    This job collects datahandler result files and extracts direct signal
    magnitudes for flow regime estimation.
    """
    datahandler_files = collect_datahandler_files_op()
    extract_direct_signal_magnitudes_op(datahandler_files=datahandler_files)


@job(
    name=Jobnames.flowfeature_fitting_ops,
    description="Job to fit FlowFeatureModel on datahandler direct signal data.",
)
def job_flowfeature_fitting_ops():
    """Fit FlowFeatureModel on direct signal data from datahandler outputs.

    This job collects datahandler result files, extracts direct signal
    magnitudes, and trains a FlowFeatureModel which is logged to MLflow.
    """
    datahandler_files = collect_datahandler_files_op()
    direct_signals = extract_direct_signal_magnitudes_op(datahandler_files=datahandler_files)
    fit_flowfeature_model_op(direct_signals=direct_signals)


@job(
    name=Jobnames.flowfeature_inference_ops,
    description="Job to generate flow features using trained FlowFeatureModel.",
)
def job_flowfeature_inference_ops():
    """Generate flow features from datahandler outputs using trained model.

    This job collects datahandler result files, extracts direct signal
    magnitudes, loads a trained FlowFeatureModel from MLflow, and generates
    flow feature predictions which are saved to parquet files.
    """
    datahandler_files = collect_datahandler_files_op()
    direct_signals = extract_direct_signal_magnitudes_op(datahandler_files=datahandler_files)
    model = load_flowfeature_model_op()
    predict_flowfeatures_op(
        datahandler_files=datahandler_files,
        direct_signals=direct_signals,
        model=model,
    )
