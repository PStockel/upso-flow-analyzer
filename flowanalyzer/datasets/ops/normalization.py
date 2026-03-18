"""Ops for computing normalization parameters for EMAT sensor datasets."""

from torch.utils.data import DataLoader

from dagster import OpExecutionContext, op
from flowanalyzer.data.sensor.bscan import BscanSampler, RawBscanDataset, collate_skip_none
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datasets.configs import (
    DatasetPipelineConfig,
)
from flowanalyzer.fingerprint.core.normalization import BscanNormalizationParams
from flowanalyzer.fingerprint.core.normalizationbatched import fit_normalization_in_batches
from flowanalyzer.utils.ioutils import check_batch_size_for_bscan


@op(required_resource_keys={"dataset_pipeline_config"})
def compute_normalization_parameters_op(
    context: OpExecutionContext,
    sensor_files: list[EmatSensorDataFile],
) -> BscanNormalizationParams:
    """Create normalization parameters for EMAT sensor dataset.

    This op fits normalization parameters from a sample of BScans in the sensor files.

    Args:
        context: Dagster op execution context providing resources and logging.
        sensor_files: List of EMAT sensor data files to compute normalization from.

    Returns:
        BscanNormalizationParams object containing fitted normalization parameters.

    Raises:
        ValueError: If sensor_files list is empty.
    """
    if not sensor_files:
        raise ValueError("Cannot compute normalization parameters: sensor_files list is empty")

    preprocessing_config: DatasetPipelineConfig = context.resources.dataset_pipeline_config
    cleaning_config = preprocessing_config.get_cleaning_config()
    sampling_config = preprocessing_config.get_sampling_config()
    measurements_config = preprocessing_config.get_load_measurements_config()

    context.log.info(f"Computing normalization parameters from {len(sensor_files)} sensor files")

    batch_size = check_batch_size_for_bscan(
        sensor_files=sensor_files,
        measurements_to_load=measurements_config.measurements_to_load,
        batch_size_in=preprocessing_config.batch_size,
        cleaned=False,
        logger=context.log,
    )

    normalization_parameters = BscanNormalizationParams(
        metric=preprocessing_config.normalization_metric
    )
    dataset = RawBscanDataset(
        files=sensor_files,
        shuffle=True,
        measurements_to_load=measurements_config.measurements_to_load,
        logger=context.log,
    )
    sampler = BscanSampler(
        dataset=dataset,
        fraction=preprocessing_config.sampling_fraction,
    )
    data_loader = DataLoader(
        dataset=dataset,
        sampler=sampler,
        batch_size=batch_size,
        collate_fn=collate_skip_none,
    )
    normalization_parameters = fit_normalization_in_batches(
        data_loader=data_loader,
        cleaning_dict=cleaning_config.model_dump(),
        sampling_dict=sampling_config.model_dump(),
        logger=context.log,
        normalization_parameters=normalization_parameters,
    )

    context.log.info("Normalization parameters computed successfully.")
    return normalization_parameters
