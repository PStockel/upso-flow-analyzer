"""
Extension to versionise Pytorch Modules using mlflow
"""

from typing import Optional

import mlflow
import torch

from flowanalyzer.utils.mlflowutils import clean_artifact_path, get_model_version


class VersionedPytorchModule:
    """Extension for Pytorch Models/Modules to enable their logging in mlflow"""

    @classmethod
    def get_model(
        cls,
        mlflow_resource: mlflow,
        run_id: Optional[str] = None,
        artifact_path: Optional[str] = None,
        registered_name: Optional[str] = None,
        version: Optional[int] = 0,
    ):
        """Gets a logged or registered Pytorch Model from mlflow

        Args:
            mlflow_resource (mlflow): Mlflow client
            run_id (str): ID of the MlFlow runs
            artifact_path (str): Path to the model artifact in the run
            registered_name (str): Name the model was registered with
            version (int): Version of the registered model
        """
        model_instance = None
        if run_id and artifact_path:
            clean_artifact_path(artifact_path)
            mlflow_instance = mlflow_resource.pytorch.load_model(f"runs:/{run_id}/{artifact_path}")
            mlflow_instance.model_id = run_id
        elif registered_name and version > 0:
            mlflow_instance = mlflow_resource.pytorch.load_model(
                f"models:/{registered_name}/{version}"
            )
            model_version = get_model_version(mlflow_resource, registered_name, version)
            mlflow_instance.version = model_version.version
            mlflow_instance.model_id = model_version.run_id
        else:
            raise ValueError(
                "Either run_id and artifact_path or registered_name and version must be provided."
            )

        mlflow_instance.model.eval()
        params = mlflow_instance.__dict__.copy()
        model_instance = cls(**params)
        model_instance.model.load_state_dict(mlflow_instance.model.state_dict())
        model_instance.eval()
        return model_instance

    def log_model(
        self,
        mlflow_resource: mlflow,
        input: Optional[torch.tensor] = None,
        artifact_path: Optional[str] = None,
    ):
        """Defines the signature for the model and logs it to mlflow.

        Args:
            mlflow_resource (mlflow): Mlflow client instance.
            input (torch.tensor): Input tensor to log.
            artifact_path (Optional[str]): Path the model should be stored withn the run
        """
        if input:
            signature = mlflow_resource.models.infer_signature(
                model_input=input.detach().cpu().numpy().astype("float64"),
                model_output=self.model(input).detach().cpu().numpy().astype("float64"),
            )
        else:
            signature = None

        artifact_path = clean_artifact_path(artifact_path) if artifact_path else None

        mlflow.pytorch.log_model(self, artifact_path or self.name, signature=signature)
