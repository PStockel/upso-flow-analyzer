"""Job definitions for datahandler feature extraction pipeline.

This module contains op-based job definitions for extracting features
from EMAT sensor data using hu-apps datahandler emulation.
"""

from dagster import job
from flowanalyzer.data.ops.loading import collect_sensor_files_op
from flowanalyzer.features.ops.extraction import extract_datahandler_features_op
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.datahandler_emulation,
    description="Job to emulate hu-apps datahandler to extract features from EMAT sensor data.",
)
def job_datahandler_emulation():
    """Extract features from EMAT sensor files using datahandler emulation.

    This job collects sensor files and processes them through the
    MpfMuxDataHandlerShortConfig to extract human-generated features.
    Results are written to HDF5 files in the output storage.

    The job uses the shared collect_sensor_files_op from Phase 1 and
    the extract_datahandler_features_op for feature extraction.
    """
    sensor_files = collect_sensor_files_op()
    extract_datahandler_features_op(sensor_files=sensor_files)
