"""Model utility functions."""

from logging import Logger
from typing import Any

import mlflow

from flowanalyzer.model.autocalibration.bayesianridgemodel import BayesianRidgeModel
from flowanalyzer.model.autocalibration.guassianprocessmodel import GaussianProcessModel
from flowanalyzer.model.autocalibration.multitasklassomodel import MultiTaskLassoModel
from flowanalyzer.model.autocalibration.randomforestmodel import RandomForestModel
from flowanalyzer.model.emlichheim.noisecleaning import EmlichheimNoiseCleaningModel
from flowanalyzer.model.fingerprint.betavariationalautoencoder import BetaVariationalAutoEncoder
from flowanalyzer.model.fingerprint.conditionalematresnetautoencoder import (
    ConditionalEmatResNetAutoEncoder,
)
from flowanalyzer.model.fingerprint.ematresnetautoencoder import EmatResNetAutoEncoder
from flowanalyzer.model.fingerprint.pretrainedresnetencoder import PretrainedResNetAutoEncoder
from flowanalyzer.model.fingerprint.pretrainedvitencoder import PretrainedViTAutoEncoder
from flowanalyzer.model.flowregime.flowfeaturemodel import FlowFeatureModel
from flowanalyzer.model.versionedmodel import VersionedModel
from flowanalyzer.utils.mlflowutils import get_model_run

BACKBONE_CLASSES = {
    "pretrainedresnet": PretrainedResNetAutoEncoder,
    "pretrainedvit": PretrainedViTAutoEncoder,
    "ematresnet": EmatResNetAutoEncoder,
    "conditionalematresnet": ConditionalEmatResNetAutoEncoder,
    "betavariational": BetaVariationalAutoEncoder,
    # Add more types as needed
}

AUTOCALIBRATION_CLASSES = {
    "bayesianridge": BayesianRidgeModel,
    "gaussianprocess": GaussianProcessModel,
    "randomforest": RandomForestModel,
    "multitasklasso": MultiTaskLassoModel,
    # Add more types as needed
}

EXPERIMENT_CLASSES = {
    "emlichheimnoisecleaning": EmlichheimNoiseCleaningModel,
}

FLOWREGIME_CLASSES = {
    "flowfeature": FlowFeatureModel,
}


def get_model_class_from_model_name(
    model_name: str,
    logger: Logger | None = None,
) -> (
    PretrainedResNetAutoEncoder
    | PretrainedViTAutoEncoder
    | EmatResNetAutoEncoder
    | ConditionalEmatResNetAutoEncoder
    | BetaVariationalAutoEncoder
    | BayesianRidgeModel
    | GaussianProcessModel
    | MultiTaskLassoModel
    | RandomForestModel
    | EmlichheimNoiseCleaningModel
    | FlowFeatureModel
):
    """
    Get the model class from the model name.

    Args:
        model_name: Name of the model.
        logger: Optional logger for logging information.

    Returns:
        Model class.
    """

    name_parts = model_name.split("-")
    model_type_str = name_parts[0]  # e.g., "bb", "fp", "ac"
    model_class_str = name_parts[1]

    if model_type_str in ["bb", "fp"]:
        cls = BACKBONE_CLASSES.get(model_class_str.lower())
    elif model_type_str == "ac":
        cls = AUTOCALIBRATION_CLASSES.get(model_class_str.lower())
    elif model_type_str == "ex":
        cls = EXPERIMENT_CLASSES.get(model_class_str.lower())
    elif model_type_str == "fr":
        cls = FLOWREGIME_CLASSES.get(model_class_str.lower())
    else:
        err_msg = f"Unknown model type prefix: {model_type_str} in model name: {model_name}"
        if logger:
            logger.error(err_msg)
        raise ValueError(err_msg)
    if cls is None:
        if model_type_str in ["bb", "fp"]:
            available_classes = list(BACKBONE_CLASSES.keys())
        else:
            available_classes = list(AUTOCALIBRATION_CLASSES.keys())
        err_msg = (
            f"Unknown model class: {model_class_str} in model name: '{model_name}'."
            f" Available classes: {available_classes}"
        )
        if logger:
            logger.error(err_msg)
        raise ValueError(err_msg)
    return cls


def check_sensorid_and_experimentid(run_config: dict[str, Any], model_name: str) -> None:
    """
    Checks if the sensor and experiment IDs in the model name match those of the input storage.

    Args:
        run_config: Run configuration dictionary.
        model_name: Name of the model.
    """
    name_parts = model_name.split("-")
    if len(name_parts) != 4:  # noqa PLR2004
        err_msg = (
            f"Model name {model_name} does not conform to expected format "
            f"'type-class-sensorid-experimentid'."
        )
        raise ValueError(err_msg)
    if not name_parts[0] == "fp":
        err_msg = f"Model type {name_parts[0]} is not 'fp' for fingerprint model."
        raise ValueError(err_msg)

    model_sensor_id = name_parts[2]
    model_experiment_id = name_parts[3]

    input_sensor_id = run_config["resources"]["emat_input_storage"]["config"]["sensor_id"]
    input_sensor_id_num = input_sensor_id.split("-")[-1]
    input_sensor_id = f"Ptn{input_sensor_id_num}"
    input_experiment_id = run_config["resources"]["emat_input_storage"]["config"]["experiment_id"]
    if model_experiment_id != input_experiment_id:
        raise ValueError(
            f"Experiment ID mismatch: model has {model_experiment_id}, "
            f"input storage has {input_experiment_id}.",
        )
    if model_sensor_id != input_sensor_id:
        raise ValueError(
            f"Sensor ID mismatch: model has {model_sensor_id}, input storage has "
            f"{input_sensor_id}.",
        )


def get_sensorid_and_experimentid_from_config(
    model_type: str,
    job_config: dict[str, dict[str, dict[str, dict[str, str]]]] | None,
    logger: Logger | None = None,
) -> tuple[str | None, str | None]:
    """
    Extracts sensor and experiment identifiers from job configuration.

    Args:
        model_type: Type of the model ('ac' for autocalibration, 'fp' for fingerprint).
        job_config: Dictionary containing job configuration parameters.
        logger: Optional logger for logging information.

    Returns:
        A tuple containing sensor and experiment identifiers.
    """

    if model_type == "ac":
        input_config: dict = job_config["resources"]["output_storage"]["config"]
    elif model_type == "fp":
        input_config: dict = job_config["resources"]["emat_input_storage"]["config"]
    elif model_type == "ex":
        input_config: dict = job_config["resources"]["emat_input_storage"]["config"]
    elif model_type == "fr":
        input_config: dict = job_config["resources"]["datahandler_input_storage"]["config"]
    else:
        err_msg = f"Unsupported model_type: {model_type}. Expected 'ac', 'fp', 'ex', or 'fr'."
        if logger:
            logger.error(err_msg)
        raise ValueError(err_msg)

    sensor_id = input_config.get("sensor_id")
    experiment_id = input_config.get("experiment_id")

    if logger:
        if sensor_id is None:
            logger.warning(
                f"Sensor ID or Experiment ID not found in job configuration for model "
                f"type: {model_type}.",
            )
        elif experiment_id is None:
            logger.warning(
                f"Experiment ID not found in job configuration for model type: {model_type}.",
            )
        logger.info(
            f"Extracted sensor_id: {sensor_id}, experiment_id: {experiment_id} "
            f"from job configuration for model type: {model_type}.",
        )
    if sensor_id:
        sensor_num = sensor_id.split("-")[-1]
        sensor_id = f"Ptn{sensor_num}"

    return sensor_id, experiment_id


def set_model_name_tag(  # noqa C901
    job_name: str,
    model: VersionedModel,
    job_config: dict[str, str] | None,
    logger: Logger | None,
) -> str:
    """
    Logs the model as tag in MLFlow.

    Args:
        job_name: Name of the job.
        model: The model instance.
        job_config: Configuration dictionary for the job.
        logger: Optional logger for logging information.
    Returns:
        The constructed model name tag.

    Raises:
        AttributeError: If the model class is unknown for the given job type.
    """

    if "fingerprint" in job_name.lower():
        model_type_str = "fp"
        model_class_str = next(
            (cls_name for cls_name, cls in BACKBONE_CLASSES.items() if isinstance(model, cls)),
            None,
        )

        if model_class_str is None:
            raise AttributeError(f"Unknown model class for fingerprint model: {type(model)}")
        model_name_tag = f"{model_type_str}-{model_class_str}"
        sensor_id, experiment_id = get_sensorid_and_experimentid_from_config(
            model_type=model_type_str,
            job_config=job_config,
            logger=logger,
        )
        model_name_tag += f"-{sensor_id}-{experiment_id}"

    elif "backbone" in job_name.lower():
        model_type_str = "bb"
        model_class_str = next(
            (cls_name for cls_name, cls in BACKBONE_CLASSES.items() if isinstance(model, cls)),
            None,
        )
        if model_class_str is None:
            raise AttributeError(f"Unknown model class for backbone model: {type(model)}")
        model_name_tag = f"{model_type_str}-{model_class_str}"
    elif "autocalibration" in job_name.lower():
        model_type_str = "ac"
        model_class_str = next(
            (
                cls_name
                for cls_name, cls in AUTOCALIBRATION_CLASSES.items()
                if isinstance(model, cls)
            ),
            None,
        )
        if model_class_str is None:
            raise AttributeError(f"Unknown model class for autocalibration model: {type(model)}")
        model_name_tag = f"{model_type_str}-{model_class_str}"
        sensor_id, experiment_id = get_sensorid_and_experimentid_from_config(
            model_type=model_type_str,
            job_config=job_config,
            logger=logger,
        )
        model_name_tag += f"-{sensor_id}-{experiment_id}"
    elif "exp" in job_name.lower():
        model_type_str = "ex"
        model_class_str = next(
            (cls_name for cls_name, cls in EXPERIMENT_CLASSES.items() if isinstance(model, cls)),
            None,
        )
        if model_class_str is None:
            if logger:
                logger.warning(f"Unknown model class for experiment model: {type(model)}")
            return
        model_name_tag = f"{model_type_str}-{model_class_str}"
        sensor_id, experiment_id = get_sensorid_and_experimentid_from_config(
            model_type=model_type_str, job_config=job_config, logger=logger
        )
        model_name_tag += f"-{sensor_id}-{experiment_id}"

    elif "flowfeature" in job_name.lower():
        model_type_str = "fr"
        model_class_str = next(
            (cls_name for cls_name, cls in FLOWREGIME_CLASSES.items() if isinstance(model, cls)),
            None,
        )
        if model_class_str is None:
            raise AttributeError(f"Unknown model class for flowregime model: {type(model)}")
        model_name_tag = f"{model_type_str}-{model_class_str}"
        sensor_id, experiment_id = get_sensorid_and_experimentid_from_config(
            model_type=model_type_str,
            job_config=job_config,
            logger=logger,
        )
        model_name_tag += f"-{sensor_id}-{experiment_id}"
    else:
        raise AttributeError(f"No Model classes for job '{job_name}' found.")

    if logger:
        logger.info(f"Logging model name tag: {model_name_tag}")
    mlflow.set_tag("model_name", model_name_tag)
    mlflow.set_tag("model_type", model_type_str)
    mlflow.set_tag("model_class", f"{model_type_str}-{model_class_str}")

    return model_name_tag


def get_model_from_class(
    model_name: str | None = None,
    run_id: str = "",
    version: int = 0,
    alias: str = "",
    logger: Logger | None = None,
    **kwargs,
) -> (
    PretrainedResNetAutoEncoder
    | PretrainedViTAutoEncoder
    | BayesianRidgeModel
    | MultiTaskLassoModel
    | GaussianProcessModel
    | RandomForestModel
    | EmatResNetAutoEncoder
    | BetaVariationalAutoEncoder
    | EmlichheimNoiseCleaningModel
    | FlowFeatureModel
):
    """
    Factory function to get an encoder based on the model type. Either a run_id or a model_name with
    a version or an alias has to be provided.

    Args:
        model_name: Name of the model (ventually the name the model was registered with).
        run_id: Unique identifier of the MLFlow run the model was trained in.
        version: Version of the model. Defaults to 0 for a newly initialized model.
        alias: Alias for the model.
        logger: Logger instance for logging information.
        **kwargs: Additional parameters specific to the model type.

    Returns:
        Encoder instance corresponding to the model type.
    """
    if run_id:
        run = get_model_run(run_id=run_id)
        cls_str = run.data.tags.get("model_class", None)
        if cls_str is None:
            err_msg = f"Model class not found in run parameters for run_id: {run_id}"
            if logger:
                logger.error(err_msg)
            raise ValueError(err_msg)
        else:
            cls = get_model_class_from_model_name(model_name=cls_str, logger=logger)
    elif model_name:
        cls = get_model_class_from_model_name(model_name=model_name, logger=logger)

    if run_id:
        return cls.get_model(
            run_id=run_id,
        )
    elif alias:
        return cls.get_model(
            registered_model_name=model_name,
            version=0,
            alias=alias,
        )
    elif version > 0:
        return cls.get_model(
            registered_model_name=model_name,
            version=version,
        )
    else:
        if logger:
            logger.info(f"Initializing new model of class {cls}.")
        return cls(
            **kwargs,
        )
