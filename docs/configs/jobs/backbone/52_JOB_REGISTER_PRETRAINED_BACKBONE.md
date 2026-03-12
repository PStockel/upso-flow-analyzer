# Job Setup Guide: Register Pretrained Backbone

This guide explains how to configure and run the **register pretrained backbone job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job registers a pretrained backbone model (e.g., `PretrainedResNetAutoEncoder` or `PretrainedViTAutoEncoder`) to MLflow. The model is loaded from code (using ImageNet-pretrained weights), logged with versioning and tagging, and made available for downstream fingerprint fitting jobs. This is a lightweight job with a single op.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- No prior job outputs are required. The pretrained model weights are included in the codebase.

______________________________________________________________________

## 1. Overview

The job is defined in `52_job_register_pretrained_backbone.yaml` and orchestrates the following 1 op:

1. `register_pretrained_backbone_op` — Load a pretrained backbone model from code and register it to MLflow with tagging and versioning

______________________________________________________________________

## 2. YAML Configuration Structure

### **ops**

Defines the operations and their parameters.

#### **register_pretrained_backbone_op**

```yaml
register_pretrained_backbone_op:
  config:
    model_name: bb-pretrainedresnet
```

Configures which pretrained backbone model to register.

- **model_name (`str`)**: Name of the pretrained model to register (e.g., `bb-pretrainedresnet` for ResNet-based autoencoder, or a ViT-based variant).

______________________________________________________________________

### **resources**

> **Note:** The `mlflow_resource` is required by this job but uses default configuration (tracking URI and artifact location from environment variables). Add an explicit `mlflow_resource` section to the YAML if you need to override these defaults.

______________________________________________________________________

## 3. Running the Job

1. **No prior job dependencies** — the pretrained model weights are included in the codebase.

2. **Edit the YAML file** to specify the desired pretrained model name.

3. **(Optional) Override MLflow configuration**:

   ```yaml
   # resources:
   #   mlflow_resource:
   #     config:
   #       tracking_uri: databricks
   ```

4. **Start the job** using Dagster or your orchestration tool, referencing this YAML file as the configuration. For running this Dagster pipeline from PowerShell, use the command:

   ```powershell
   dagster job execute `
     -m flowanalyzer.definitions `
     -j 52_job_register_pretrained_backbone `
     --config "./configs/jobs/backbone/52_job_register_pretrained_backbone.yaml"
   ```

______________________________________________________________________

## 4. Tips

- **Environment Variables**: You can override MLflow tracking URI and artifact location using environment variables (see `resources.py` for details).
- **MLflow Tracking**: The registered model is logged to MLflow with tags and versioning. Use `poe mlflow-ui` to inspect the registered model.
- **Model Selection**: The `model_name` determines which autoencoder architecture is loaded. Available models are defined in the model registry.
- **Downstream Usage**: After registration, the pretrained backbone can be loaded by `00_job_fingerprint_fitting` using the registered model name and alias.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/backbone/ops/registration.py` and update the YAML as needed for your use case.**
