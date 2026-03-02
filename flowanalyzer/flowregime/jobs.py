"""Dagster job definitions for flow regime estimation."""

from dagster import job
from flowanalyzer.flowregime.ops.estimation import (
    collect_datahandler_files_op,
    extract_direct_signal_magnitudes_op,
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
