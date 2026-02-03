"""Flowanalyzer package initialization and warning filters configuration."""

import warnings

import dagster

# Suppress Dagster ConfigArgumentWarning.
# These warnings are emitted when Dagster inspects or loads configuration
# (e.g., for jobs, ops, or resources) and encounters arguments that are
# considered deprecated or non-standard but are expected and intentionally
# used in this project. They are safe to ignore for our supported
# configurations and would otherwise produce noisy logs every time the
# package is imported or the Dagster environment is initialized.
warnings.filterwarnings("ignore", category=dagster.ConfigArgumentWarning)
