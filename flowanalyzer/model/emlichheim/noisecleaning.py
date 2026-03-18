"""Base module for noise cleaning model classes (Emlichheim)."""

import logging
from typing import Any

import mlflow
from mlflow.pyfunc import PyFuncModel

from flowanalyzer.emlichheim.core.doppler_evaluation import DopplerStateData
from flowanalyzer.emlichheim.core.transfer_function import TransferFunctionModel
from flowanalyzer.model.versionedmodel import VersionedModel
from flowanalyzer.utils.mlflowutils import get_model_run


class EmlichheimNoiseCleaningModel(mlflow.pyfunc.PythonModel, VersionedModel):
    """Class for noise cleaning model used in Emlichheim."""

    # pyfunc model which is logged to submodules
    transfer_function_model: TransferFunctionModel | PyFuncModel
    nco_frequency: float

    def _initialize_model(self, **kwargs):
        """
        Initalize the EmlichheimNoiseCleaningModel.
        Args:
            **kwargs: Hyperparameters for the model.
                Supported kwargs:
                - nco_frequency (float): NCO frequency of the sensor the model is trained for.
        """
        self.nco_frequency = float(kwargs.get("nco_frequency"))

        self.transfer_function_model = TransferFunctionModel(
            nco_frequency=self.nco_frequency,
        )

    # TODO(André): Generalize to inverse of to_params_dict in VersionedModel?
    # We could also get rid of this if the parameter handling is entirely managed
    # in the logged submodule or if the superclass itself is used for logging and
    # loading.
    @classmethod
    def get_model_params(
        cls,
        model_name: str | None = None,
        run_id: str | None = None,
        version: int | None = 0,
        alias: str | None = "",
    ) -> dict[str, Any]:
        """Retrieves the parameters logged during the MLflow run.

        Args:
            model_name (str): Name of the model.
            run_id (str): Unique identifier of the MFlow run the model was trained in.
            version (Optional[int]): Version of the model.
            alias (Optional[str]): Alias of the registered model version.

        Returns:
            dict[str, Any]: Dictionary of model parameters.
        """

        params = {}

        run = get_model_run(run_id=run_id, model_name=model_name, version=version, alias=alias)

        params["run_id"] = run.info.run_id
        params["name"] = run.data.params["name"]

        model_name = run.data.tags["model_name"]
        params["registered_name"] = model_name or ""

        params["nco_frequency"] = float(run.data.params["nco_frequency"])

        return params

    def log_model(
        self,
        artifact_path: str | None = None,
    ):
        """Logs the model to MLflow.

        Args:
        input_tensor (Optional[torch.Tensor]): Optional Input tensor to log to provide
            model signature in mlflow.
        artifact_path (Optional[str]): Optional path to the model file within
            the MLflow artifact store.

        """

        mlflow.pyfunc.log_model(artifact_path=artifact_path, python_model=self, signature=None)
        mlflow.pyfunc.log_model(
            python_model=self.transfer_function_model, artifact_path=f"{artifact_path}/submodules"
        )

    @classmethod
    def get_model(
        cls,
        run_id: str | None = None,
        registered_model_name: str | None = None,
        version: int | None = 0,
        alias: str | None = "",
    ):
        """Retrieves a logged or registered model from MLflow. Requires either the
        run_id the trained model was trained in (equals its run_id) or the name the model
        was registered with and the version.

        Args:
            run_id (Optional[str]): Unique identifier of the MLFlow run the model was trained in.
            registered_model_name (Optional[str]): Name of the registered model.
            version (Optional[int]): Version of the model.
            alias (Optional[str]): Alias of the model.

        Returns:
            EmlichheimNoiseCleaningModel: The loaded noise cleaning model with
                a fitted transfer function submodel of type PyFuncModel.

        """
        params = cls.get_model_params(
            run_id=run_id,
            model_name=registered_model_name,
            version=version,
            alias=alias,
        )

        instance = cls(**params)

        artifact_path = f"{instance.name}/submodules"
        instance.transfer_function_model = mlflow.pyfunc.load_model(
            f"runs:/{params['run_id']}/{artifact_path}",
        )

        return instance

    # TODO(André): Check if this works with a state generator
    def fit(
        self,
        doppler_states: list[DopplerStateData],
        logger: logging.Logger | None = None,
    ):
        """
        Fit the noise cleaning model to the provided state data.

        Args:
            doppler_states: List of doppler state data to fit the model on.
            logger (Optional[logging.Logger]): Logger for logging information.
        """

        self.transfer_function_model.fit(doppler_states=doppler_states, logger=logger)

        self.log_model(artifact_path=self.name)
