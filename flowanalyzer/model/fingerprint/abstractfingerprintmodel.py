"""Base module for fingerprint model classes."""

import ast
from abc import abstractmethod
from typing import Any, Optional

import mlflow

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.fingerprint.ops.normalization import NormalizationParameters
from flowanalyzer.fingerprint.ops.postprocessing import PostprocessingParameters
from flowanalyzer.model.versionedmodel import VersionedModel
from flowanalyzer.utils.mlflowutils import get_model_run, get_run_artifact_storage, str_to_bool


class AbstractFingerprintModel(mlflow.pyfunc.PythonModel, VersionedModel):
    """Abstract base class for fingerprint models. A fingerprint model is used for generating
    a fingerprint from BScan data."""

    cleaning: dict | None
    sampling: dict | None
    emat_loading: dict | None
    normalization_parameters: NormalizationParameters | None
    postprocessing_parameters: PostprocessingParameters | None

    def __init__(  # noqa: PLR0913
        self,
        name: Optional[str] = None,
        run_id: Optional[str] = None,
        version: Optional[int] = 0,
        normalization_parameters: Optional[NormalizationParameters] = None,
        postprocessing_parameters: Optional[PostprocessingParameters] = None,
        cleaning: Optional[dict] = None,
        sampling: Optional[dict] = None,
        emat_loading: Optional[dict] = None,
        **kwargs,
    ):
        """
        Initializes the base model attributes.
        The model for inference is initialized in _initialize_model.

        Args:
            name (str): Name of the model.
            run_id (str): Unique identifier of the MLFlow run the model was trained in.
            version (str): Version of the model defaults to 0 for a newly initialized model
            cleaning (dict): Cleaning parameters.
            sampling (dict): Sampling parameters.
            normalization_parameters (NormalizationParameters): Normalization parameters.
            postprocessing_parameters (PostprocessingParameters): Postprocessing parameters.
        """

        super().__init__(name=name, run_id=run_id, version=version, **kwargs)
        self.normalization_parameters = normalization_parameters
        self.cleaning = cleaning
        self.sampling = sampling
        self.emat_loading = emat_loading
        self.postprocessing_parameters = postprocessing_parameters

    @abstractmethod
    def get_channeled_bscan(self, bscan: BScan) -> BScan:  # TODO: is this model specific?
        """
        Creates a single-channeled BScan.
        Args:
            bscan: BScan object to encode.
        Returns:
            BScan: A single channeled BScan.
        """
        pass

    def channel_bscans(self, bscans: list[BScan]) -> list[BScan]:  # TODO: is this model specific?
        """
        Transform a list of BScans into a list of appropriate input
        tensors for the encoder and decoder model.
        BScans are prepared for encoding by restructuring.

        Args:
            bscans: List of BScan objects to encode.

        Returns:
            List[BScan]: List of channeled bscans.
        """
        bscans_channeled = []

        for bscan in bscans:
            bscan_channeled = self.get_channeled_bscan(bscan=bscan)
            bscans_channeled.append(bscan_channeled)
        return bscans_channeled

    def log_normalization(self, normalization: NormalizationParameters):
        """Logs the normalization parameters to MLflow artifact storage.

        Args:
            normalization: Normalization parameters to log.
        """
        data_storage = get_run_artifact_storage(self.run_id)
        normalization.save(data_storage, subdir=self.name)

    def log_postprocessing(self, postprocessing: PostprocessingParameters):
        """Logs the postprocessing parameters to MLflow artifact storage.

        Args:
            postprocessing: Postprocessing parameters to log.
        """
        data_storage = get_run_artifact_storage(self.run_id)
        postprocessing.save(data_storage, subdir=self.name)

    @classmethod
    def get_logged_postprocessing(cls, run_id: str, model_name: str):
        """Retrieves the logged postprocessing parameters from MLflow.

        Args:
            run_id: Unique identifier of the MLFlow run the model was trained in.
            model_name: Name of the MLflow model.
        """
        data_storage = get_run_artifact_storage(run_id=run_id)
        return PostprocessingParameters.load(data_storage, subdir=model_name)

    @classmethod
    def get_logged_normalization(cls, run_id: str, model_name: str):
        """Retrieves the logged normalization parameters from MLflow.

        Args:
            run_id: Unique identifier of the MLFlow run the model was trained in.
            model_name: Name of the MLflow model.
        """
        # data_storage points at artifact_path/<run_id>/artifacts
        data_storage = get_run_artifact_storage(run_id)
        return NormalizationParameters.load(data_storage, subdir=model_name)

    def log_model_specifics(self):
        """Logs model-specific parameters to MLflow at the end of the training run."""
        if self.normalization_parameters is not None:
            self.log_normalization(self.normalization_parameters)
        if self.postprocessing_parameters is not None:
            self.log_postprocessing(self.postprocessing_parameters)

    @classmethod
    def get_model_params(  # noqa: PLR0912 C901
        cls,
        model_name: Optional[str] = None,
        run_id: Optional[str] = None,
        version: Optional[int] = 0,
        alias: Optional[str] = "",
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
        sampling = {}
        cleaning = {}
        emat_loading = {}

        run = get_model_run(run_id=run_id, model_name=model_name, version=version, alias=alias)

        for key, value in run.data.params.items():
            if key.startswith("sampling_"):
                sampling[key.replace("sampling_", "")] = (
                    str_to_bool(value) if key == "sampling_save" else int(value)
                )
            elif key.startswith("cleaning_"):
                cleaning[key.replace("cleaning_", "")] = (
                    str_to_bool(value) if key == "cleaning_interpolate" else value
                )
            elif key.startswith("emat_loading_"):
                emat_loading[key.replace("emat_loading_", "")] = (
                    list(ast.literal_eval(value))
                    if key == "emat_loading_measurements_to_load"
                    else value
                )
            # to ensure backwards compatibility, the following keys are mapped to the new keys
            # TODO: remove this mapping in future versions
            elif key == "input_size":
                params["input_size"] = tuple(ast.literal_eval(value))
            elif key == "output_size":
                params["output_size"] = tuple(ast.literal_eval(value))
            elif key == "in_channels":
                params["input_channels"] = int(value)
            elif key == "out_channels":
                params["output_channels"] = int(value)
            elif key in ["embedding_size", "latent_dim"]:
                params["embedding_size"] = int(value)
            elif "channels" in key or key in ["blocks_per_stage", "version", "num_stages"]:
                params[key] = int(value)
            else:
                params[key] = value

        params["run_id"] = run.info.run_id
        params["sampling"] = sampling
        params["cleaning"] = cleaning
        params["emat_loading"] = emat_loading

        params["name"] = run.data.params["name"]
        model_name = run.data.tags["model_name"]
        params["registered_name"] = model_name if model_name is not None else ""

        if "num_stages" not in params:
            params["num_stages"] = 2

        if (
            "output_size" not in params and "input_size" in params
        ):  # TODO: this is just a temporary fix
            params["output_size"] = params["input_size"]

        try:
            params["normalization_parameters"] = cls.get_logged_normalization(
                run_id=run.info.run_id, model_name=params["name"]
            )
        except FileNotFoundError:
            print("No normalization parameters were logged for this model")

        try:
            params["postprocessing_parameters"] = cls.get_logged_postprocessing(
                run_id=run.info.run_id, model_name=params["name"]
            )
        except FileNotFoundError:
            print("No postprocessing parameters were logged for this model")

        return params
