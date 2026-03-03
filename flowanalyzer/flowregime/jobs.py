"""Dagster job definitions for flow regime and flow feature workflows."""

from dagster import job
from flowanalyzer.flowregime.ops.estimation import (
    collect_datahandler_files_op,
    extract_direct_signal_magnitudes_op,
)
from flowanalyzer.flowregime.ops.fitting import fit_flowfeature_model_op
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
