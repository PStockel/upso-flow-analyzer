"""Job definitions for model registration pipeline.

This module contains op-based job definitions for registering pretrained models to MLflow.
"""

from dagster import job

from flowanalyzer.model.ops.registration import register_pretrained_backbone_op
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.register_pretrained_backbone_ops,
    description="Register pretrained backbone model to MLflow.",
)
def job_register_pretrained_backbone_ops():
    """Register pretrained backbone model for fingerprint calculation."""
    register_pretrained_backbone_op()
