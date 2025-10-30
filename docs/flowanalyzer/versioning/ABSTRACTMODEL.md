# Model Versioning Overview

This document describes the model versioning system implemented in the `flowanalyzer` package, focusing on standardized logging, tracking, and retrieval of models using MLflow. The design supports PyTorch models, autoencoders, and custom models, ensuring reproducibility and traceability for experiments.

## Key Components

### 1. Abstract Model Base

- **`AbstractModelBase`**: The main abstract base class for models. Inherits from `VersionedAbstractModel` and provides:
  - Standardized attributes (`model_id`, `name`, `version`, etc.)
  - Initialization and parameter management
  - Abstract methods for model initialization and forward pass
  - Utility for building model artifact paths

### 2. MLflow Versioning Mixin

- **`VersionedAbstractModel`**: Mixin for MLflow logging and tracking.
  - Context manager for logging training runs (`log_training`)
  - Abstract methods for logging and retrieving models
  - Logging and retrieval of normalization parameters
  - Utility for extracting run parameters and input datasets

### 3. PyTorch Model Support

- **`VersionedPytorchModule`**: Extension for PyTorch models.
  - Methods for logging and loading PyTorch models via MLflow
  - Handles both run-based and registered model retrieval
  - Ensures model state and device setup

### 4. Encoder/Decoder Structure

- **`BaseEncoderModel` / `BaseDecoderModel`**: Abstract base classes for encoder and decoder models.

  - Standardized initialization and path management
  - Abstract forward methods

- **`BaseAutoEncoder`**: Combines encoder and decoder, supports embedding and channeling of BScans.

  - Handles submodule logging and retrieval
  - Provides methods for training, embedding, and forward pass

## Usage Guide

### Logging a Model

1. **Initialize your model** (subclassing `AbstractModelBase` or `BaseAutoEncoder`).
1. **Start an MLflow run** using the context manager:
   ```python
   with model.log_training(mlflow, params, tags) as run:
       # Train your model here
       # log additional trainings metrics
       model.log_model(mlflow, input_tensor)
   ```
1. **Log normalization parameters** (if applicable):
   ```python
   model.log_normalization(normalization_params, mlflow)
   ```

### Logging PyTorch Models

- Use `VersionedPytorchModule` for direct PyTorch model logging:
  ```python
  model.log_model(mlflow, input_tensor, artifact_path="my_model")
  ```

### Retrieving a Model

- **By run ID:**
  ```python
  loaded_model = MyModelClass.get_model(mlflow, run_id="your_run_id")
  ```
- **By registered name and version:**
  ```python
  loaded_model = MyModelClass.get_model(mlflow, registered_name="my_model", version=1)
  ```

### Accessing Model Parameters

- Retrieve parameters and normalization:
  ```python
  params = MyModelClass.get_model_params(mlflow, run_id="your_run_id")
  normalization = params["normalization_parameters"]
  ```

### Logging Input Data

- Log input BScans for traceability:
  ```python
  model.log_input_bscans(bscans, mlflow, name="bscans")
  ```

## Best Practices

- Always use the provided context manager for MLflow runs to ensure proper logging and cleanup.
- Implement required abstract methods in your model subclasses.
- Use standardized artifact paths and naming conventions for reproducibility.
- Log normalization and preprocessing parameters for full experiment traceability.

## Extending the System

- Subclass `AbstractModelBase` or `BaseAutoEncoder` for new model types.
- Implement the abstract methods (`_initialize_model`, `forward`, `log_model`, etc.).
- Use the mixins and utilities for consistent MLflow integration.

______________________________________________________________________

**For detailed API and method documentation, refer to the docstrings in each class.**
