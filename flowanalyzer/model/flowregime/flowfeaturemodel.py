"""Wrapper model that holds all flow features."""

import logging
from typing import Any

import mlflow

from flowanalyzer.data.flow.feature import (
    Feature,
)
from flowanalyzer.model.flowregime.abstractfeaturecalculator import AbstractFeatureCalculator
from flowanalyzer.model.flowregime.flowstabilitycalculator import FlowStabilityCalculator
from flowanalyzer.model.flowregime.flowstatisticscalculator import FlowStatisticsCalculator
from flowanalyzer.model.flowregime.liquidcoveragecalculator import LiquidCoverageCalculator
from flowanalyzer.model.versionedmodel import VersionedModel
from flowanalyzer.utils.mlflowutils import (
    get_model_run,
)


class FlowFeatureModel(mlflow.pyfunc.PythonModel, VersionedModel):
    """Abstract wrapper class for flow features models. Each flow feature model is used for
    generating a flow features from input and reference data. The FlowFeatureModel class
    holds individual AbstractFeatureCalculator class objects that are used to predict
    the individual flow features."""

    feature_calculators: dict[str:AbstractFeatureCalculator]

    def _initialize_model(
        self,
        **kwargs: dict,
    ):
        """
        Initialize the wrapper class 'FlowFeatureModel' that holds the
        individual feature calculators of class 'abstractfeaturecalculator'.
        """

        self.feature_calculators = {}

        flowstability_calculator = FlowStabilityCalculator()
        liquidcoverage_calculator = LiquidCoverageCalculator()
        mean_calculator = FlowStatisticsCalculator(statistics="roll_mean_of_ds")
        min_calculator = FlowStatisticsCalculator(statistics="roll_min_of_ds")
        max_calculator = FlowStatisticsCalculator(statistics="roll_max_of_ds")
        std_calculator = FlowStatisticsCalculator(statistics="roll_std_of_ds")

        self.feature_calculators["flow_stability"] = flowstability_calculator
        self.feature_calculators["liquid_coverage"] = liquidcoverage_calculator
        self.feature_calculators["roll_mean_of_ds"] = mean_calculator
        self.feature_calculators["roll_min_of_ds"] = min_calculator
        self.feature_calculators["roll_max_of_ds"] = max_calculator
        self.feature_calculators["roll_std_of_ds"] = std_calculator

    def fit(
        self,
        logger: logging.Logger | None = None,
        **kwargs: dict,
    ):
        """
        Fit all flow feature calculators. The fit method calls the fit
        methods of all calculator models that are contained in
        self.feature_calculators. Note that all calculators must implement
        their own predict method.

        Args:
            kwargs: Keyword arguments containing the individual
                model fitting parameters.
            logger: A logger object to use for logging messages.
        """

        for calculator_key, calculator in self.feature_calculators.items():
            calculator.fit(logger=logger, **kwargs)

        self.log_model(artifact_path=self.name)

        if logger is not None:
            logger.log("FlowFeatureCalculators fitting successfully completed.")

    def predict(
        self,
        logger: logging.Logger | None = None,
        **kwargs: dict,
    ) -> list[list[Feature]]:
        """
        Predict the flow regime features for the given keyword arguments. The
        predict method calls the predict methods of all calculator models that
        are contained in self.feature_calculators. Note that all calculators
        must implement their own predict method.

        Args:
            kwargs: Keyword arguments containing the individual
                calculator fitting parameters.
            logger: A logger object to use for logging messages.

        Returns:
            List of predicted flow regime features.
        """

        output = {
            calculator_key: calculator.predict(data=kwargs)
            for calculator_key, calculator in self.feature_calculators.items()
        }

        if logger is not None:
            logger.log("FlowFeatureCalculator prediction successfully completed.")

        return output

    @classmethod
    def get_model_params(
        cls,
        model_name: str | None = None,
        run_id: str | None = None,
        version: int = 0,
        alias: str = "",
    ) -> dict[str, Any]:
        """Retrieves the parameters logged during the MLflow run.

        Args:
            model_name (str): Name of the model.
            run_id (str): ID of the MLflow run.
            version (Optional[int]): Version of the model.
            alias (Optional[str]): Alias of the model.

        Returns:
            dict[str, Any]: Dictionary of model parameters.
        """

        run = get_model_run(run_id=run_id, model_name=model_name, version=version, alias=alias)

        params = {}
        params["run_id"] = run.info.run_id

        params["name"] = run.data.params["name"]
        params["registered_name"] = model_name if model_name is not None else ""

        return params

    def log_model(
        self,
        artifact_path: str | None = None,
    ):
        """Logs the model to MLflow.

        Args:
            artifact_path (Optional[str]): Optional path to the model file within
                the MLflow artifact store.
        """

        mlflow.pyfunc.log_model(artifact_path=artifact_path, python_model=self, signature=None)

        for _, calculator in self.feature_calculators.items():
            cls_name = calculator.get_class_name()
            mlflow.pyfunc.log_model(
                python_model=calculator,
                artifact_path=f"{artifact_path}/submodules/{cls_name}",
            )

    @classmethod
    def get_model(
        cls,
        run_id: str | None = None,
        registered_model_name: str | None = None,
        version: int = 0,
        alias: str = "",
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
            Loaded model from mlflow
        """

        params = cls.get_model_params(
            run_id=run_id,
            model_name=registered_model_name,
            version=version,
            alias=alias,
        )

        instance = cls(**params)

        for calculator_key, calculator in instance.feature_calculators.items():
            instance.feature_calculators[calculator_key] = mlflow.pyfunc.load_model(
                f"runs:/{params['run_id']}/{instance.name}/submodules/{calculator.get_class_name()}",
            )

        return instance
