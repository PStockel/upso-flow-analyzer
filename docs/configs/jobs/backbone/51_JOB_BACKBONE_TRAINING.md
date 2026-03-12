# Job Setup Guide: Backbone Model Training

This guide explains how to configure and run the **backbone model training job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job trains and evaluates a backbone autoencoder model (e.g., ResNet-based variational autoencoder) for fingerprint calculation from EMAT sensor data. The pipeline loads dataset metadata, retrieves train/validation/test file splits, trains the model with configurable architecture and hyperparameters, evaluates it on the test set, and logs all artifacts to MLflow.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- A generated dataset must be available in the configured `dataset_storage` (produced by `50_job_dataset_generation`).

______________________________________________________________________

## 1. Overview

The job is defined in `51_job_backbone_training.yaml` and orchestrates the following 6 ops:

1. `load_datasets_metadata_op` — Load dataset metadata (train, test, validation splits) from the dataset storage
2. `get_train_files_op` — Retrieve training dataset files (aliased `get_dataset_files_op`)
3. `get_validation_files_op` — Retrieve validation dataset files (aliased `get_dataset_files_op`)
4. `get_test_files_op` — Retrieve test dataset files (aliased `get_dataset_files_op`)
5. `train_backbone_model_op` — Train the backbone autoencoder model on training data with validation monitoring
6. `evaluate_backbone_model_op` — Evaluate the trained model on test data
7. `log_backbone_model_op` — Log the trained model, metrics, and artifacts to MLflow

> **Note:** The `get_dataset_files_op` is called three times with different aliases (`get_train_files_op`, `get_validation_files_op`, `get_test_files_op`) to retrieve each dataset split. `log_backbone_model_op` runs with internally derived parameters.

______________________________________________________________________

## 2. YAML Configuration Structure

### **ops**

Defines the operations and their parameters.

#### **load_datasets_metadata_op**

```yaml
load_datasets_metadata_op:
  config:
    name: backbone_dataset
    version: 0
```

Configures which dataset to load for training.

- **name (`str`)**: Name of the dataset (must match the `dataset_name` used in `50_job_dataset_generation`).
- **version (`int`)**: Dataset version number. Use `0` for the latest version.

#### **train_backbone_model_op**

```yaml
train_backbone_model_op:
  config:
    batch_size: 32
    epochs: 50
    learning_rate: 0.001
    model_name: bb-ematresnet
    model_params:
      base_channels: 64
      beta: 0.0002
      blocks_per_stage: 1
      embedding_size: 256
      input_channels: 32
      input_size:
      - 128
      - 103
      momentum: 0.9
      num_stages: 3
      orthogonality_loss_scaling: 0.1
      output_channels: 32
      reconstruction_loss_scaling: 1.0
      weight_decay: 0.0001
    train_sampling: 1.0
    val_sampling: 1.0
```

Configures the backbone model architecture and training hyperparameters.

- **model_name (`str`)**: Name of the model architecture to instantiate (e.g., `bb-ematresnet` for ResNet-based autoencoder).
- **epochs (`int`)**: Number of training epochs.
- **learning_rate (`float`)**: Learning rate for the optimizer.
- **batch_size (`int`)**: Training batch size.
- **train_sampling (`float`)**: Fraction of training data to use (1.0 = all data).
- **val_sampling (`float`)**: Fraction of validation data to use.
- **model_params (`dict[str, Any]`)**: Architecture-specific hyperparameters:
  - **input_size (`list[int]`)**: Shape of input B-scans `[height, width]`.
  - **input_channels (`int`)**: Number of input channels (typically `num_measurements × 2` for real + complex).
  - **output_channels (`int`)**: Number of output channels for reconstruction.
  - **base_channels (`int`)**: Number of base channels after first convolution.
  - **num_stages (`int`)**: Number of stages in the ResNet encoder/decoder.
  - **blocks_per_stage (`int`)**: Number of residual blocks per stage.
  - **embedding_size (`int`)**: Dimensionality of the embedding/latent space.
  - **beta (`float`)**: Beta factor for Kullback-Leibler divergence loss.
  - **reconstruction_loss_scaling (`float`)**: Scaling factor for reconstruction loss.
  - **orthogonality_loss_scaling (`float`)**: Scaling factor for orthogonality regularization loss.
  - **momentum (`float`)**: Momentum parameter for the optimizer.
  - **weight_decay (`float`)**: Weight decay (L2 regularization) for the optimizer.

#### **evaluate_backbone_model_op**

```yaml
evaluate_backbone_model_op:
  config:
    test_sampling: 1.0
```

Configures evaluation of the trained model on the test set.

- **test_sampling (`float`)**: Fraction of test data to use for evaluation (1.0 = all test data).

______________________________________________________________________

### **resources**

Defines storage and tracking configuration.

> **Note:** The `dataset_storage` and `mlflow_resource` resources are required by this job but use default configuration. Add explicit sections to the YAML if you need to override defaults (e.g., to point to a specific dataset base path or MLflow tracking URI).

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above).

   - A dataset with the specified name and version must exist in the dataset storage.

2. **Edit the YAML file** to match your dataset name, model architecture, and training hyperparameters.

3. **(Optional) Override resource defaults** by adding resource sections:

   ```yaml
   # resources:
   #   dataset_storage:
   #     config:
   #       dataset_base_path: ./data/datasets
   #   mlflow_resource:
   #     config:
   #       tracking_uri: databricks
   ```

4. **Start the job** using Dagster or your orchestration tool, referencing this YAML file as the configuration. For running this Dagster pipeline from PowerShell, use the command:

   ```powershell
   dagster job execute `
     -m flowanalyzer.definitions `
     -j 51_job_backbone_training `
     --config "./configs/jobs/backbone/51_job_backbone_training.yaml"
   ```

______________________________________________________________________

## 4. Tips

- **Environment Variables**: You can override storage paths using environment variables (see `resources.py` for details).
- **MLflow Tracking**: The trained model, training metrics, and artifacts are logged to MLflow. Use `poe mlflow-ui` to inspect runs and compare experiments.
- **Model Variants**: Change `model_name` and `model_params` to experiment with different architectures (e.g., ViT-based autoencoders).
- **Data Sampling**: Reduce `train_sampling` for faster experimentation on a subset of the data.
- **Debugging**: Use Dagster logs to monitor training progress and troubleshoot issues.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/backbone` and update the YAML as needed for your use case.**
