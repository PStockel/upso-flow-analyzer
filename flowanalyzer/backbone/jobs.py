"""Job definitions for backbone training pipeline.

This module contains op-based job definitions for training backbone models from EMAT datasets.
"""

from dagster import job
from flowanalyzer.backbone.ops.get_dataset_data import (
    get_dataset_files_op,
    load_dataset_metadata_op,
    read_camera_reference_op,
    read_mpfloop_reference_op,
)
from flowanalyzer.backbone.ops.model_training import (
    evaluate_backbone_model_op,
    log_backbone_model_op,
    train_backbone_model_op,
)
from flowanalyzer.backbone.ops.registration import register_pretrained_backbone_op
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.backbone_training,
    description="Job to train and evaluate backbone model for fingerprint calculation.",
)
def job_backbone_training():
    """Train and evaluate backbone model for fingerprint calculation"""
    train_metadata, test_metadata, val_metadata = load_dataset_metadata_op()

    # alias needed for Dagster when using the same op multiple times in a job
    train_files = get_dataset_files_op.alias("get_train_files_op")(metadata=train_metadata)
    val_files = get_dataset_files_op.alias("get_validation_files_op")(metadata=val_metadata)
    test_files = get_dataset_files_op.alias("get_test_files_op")(metadata=test_metadata)

    train_mpfloop_reference = read_mpfloop_reference_op.alias("read_train_mpfloop_reference_op")(
        metadata=train_metadata
    )
    val_mpfloop_reference = read_mpfloop_reference_op.alias("read_val_mpfloop_reference_op")(
        metadata=val_metadata
    )
    test_mpfloop_reference = read_mpfloop_reference_op.alias("read_test_mpfloop_reference_op")(
        metadata=test_metadata
    )

    train_camera_reference = read_camera_reference_op.alias("read_train_camera_reference_op")(
        metadata=train_metadata
    )
    val_camera_reference = read_camera_reference_op.alias("read_val_camera_reference_op")(
        metadata=val_metadata
    )
    test_camera_reference = read_camera_reference_op.alias("read_test_camera_reference_op")(
        metadata=test_metadata
    )

    trained_model = train_backbone_model_op(
        train_files=train_files,
        train_metadata=train_metadata,
        val_files=val_files,
        val_metadata=val_metadata,
        train_mpfloop_reference=train_mpfloop_reference,
        val_mpfloop_reference=val_mpfloop_reference,
        train_camera_reference=train_camera_reference,
        val_camera_reference=val_camera_reference,
    )

    evaluated_model = evaluate_backbone_model_op(
        test_files=test_files,
        test_metadata=test_metadata,
        trained_model=trained_model,
        test_mpfloop_reference=test_mpfloop_reference,
        test_camera_reference=test_camera_reference,
    )

    log_backbone_model_op(
        evaluated_model=evaluated_model,
        train_metadata=train_metadata,
    )


@job(
    name=Jobnames.register_pretrained_backbone,
    description="Register pretrained backbone model to MLflow.",
)
def job_register_pretrained_backbone():
    """Register pretrained backbone model for fingerprint calculation."""
    register_pretrained_backbone_op()
