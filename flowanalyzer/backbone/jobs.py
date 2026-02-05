"""Job definitions for backbone training pipeline.

This module contains op-based job definitions for training backbone models from EMAT datasets.
"""

from dagster import job
from flowanalyzer.backbone.ops.get_dataset_data import (
    get_dataset_files_op,
    load_datasets_metadata_op,
)
from flowanalyzer.backbone.ops.model_training import (
    evaluate_backbone_model_op,
    log_backbone_model_op,
    train_backbone_model_op,
)


@job
def job_backbone_training_ops():
    """Train and evaluate backbone model for fingerprint calculation.

    This job orchestrates the complete backbone training pipeline:
    1. Loads dataset metadata for train, validation, and test sets
    2. Collects all sensor files for each dataset split
    3. Trains the backbone model using train and validation data
    4. Evaluates the trained model on the test set
    5. Logs the model and metrics to MLflow

    The job supports concurrent execution with different configurations.
    """
    # Load metadata for all three dataset splits (returns 3 separate outputs)
    train_metadata, test_metadata, val_metadata = load_datasets_metadata_op()

    # Collect sensor files for each split
    train_files = get_dataset_files_op.alias("get_train_files_op")(metadata=train_metadata)
    val_files = get_dataset_files_op.alias("get_validation_files_op")(metadata=val_metadata)
    test_files = get_dataset_files_op.alias("get_test_files_op")(metadata=test_metadata)

    # Train the model
    trained_model = train_backbone_model_op(train_files, train_metadata, val_files, val_metadata)

    # Evaluate on test set
    evaluated_model = evaluate_backbone_model_op(test_files, test_metadata, trained_model)

    # Log to MLflow
    log_backbone_model_op(evaluated_model, train_metadata)
