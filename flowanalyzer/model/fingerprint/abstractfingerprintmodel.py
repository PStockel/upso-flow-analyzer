"""Base module for fingerprint model classes."""

import ast
from abc import abstractmethod
from typing import Any, Optional

import mlflow

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.model.versionedmodel import VersionedModel
from flowanalyzer.utils.mlflowutils import get_model_run, str_to_bool


class AbstractFingerprintModel(mlflow.pyfunc.PythonModel, VersionedModel):
    """Abstract base class for fingerprint models. A fingerprint model is used for generating
    a fingerprint from BScan data."""

    def __init__(  # noqa: PLR0913
        self,
        name: Optional[str] = None,
        run_id: Optional[str] = None,
        version: Optional[int] = 0,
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
        """

        super().__init__(name=name, run_id=run_id, version=version, **kwargs)
        self.cleaning = cleaning
        self.sampling = sampling
        self.emat_loading = emat_loading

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

    @classmethod
    def get_model_params(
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
            elif key in ["input_size", "output_size"]:
                params[key] = tuple(ast.literal_eval(value))
            elif "channels" in key or key in [
                "blocks_per_stage",
                "version",
                "num_stages",
                "embedding_size",
            ]:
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

        return params
