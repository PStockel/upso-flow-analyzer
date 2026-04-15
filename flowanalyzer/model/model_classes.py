"""Model classes."""

from flowanalyzer.model.autocalibration.bayesianridgemodel import BayesianRidgeModel
from flowanalyzer.model.autocalibration.guassianprocessmodel import GaussianProcessModel
from flowanalyzer.model.autocalibration.linearregressionmodel import LinearRegressionModel
from flowanalyzer.model.autocalibration.multitasklassomodel import MultiTaskLassoModel
from flowanalyzer.model.autocalibration.randomforestmodel import RandomForestModel
from flowanalyzer.model.emlichheim.noisecleaning import EmlichheimNoiseCleaningModel
from flowanalyzer.model.fingerprint.betavariationalautoencoder import BetaVariationalAutoEncoder
from flowanalyzer.model.fingerprint.conditionalematresnetautoencoder import (
    ConditionalEmatResNetAutoEncoder,
)
from flowanalyzer.model.fingerprint.ematresnetautoencoder import EmatResNetAutoEncoder
from flowanalyzer.model.fingerprint.pretrainedconvnextencoder import PretrainedConvNextAutoEncoder
from flowanalyzer.model.fingerprint.pretrainedresnetencoder import PretrainedResNetAutoEncoder
from flowanalyzer.model.fingerprint.pretrainedvitencoder import PretrainedViTAutoEncoder
from flowanalyzer.model.flowregime.flowfeaturemodel import FlowFeatureModel

PRETRAINED_CLASSES = {
    "pretrainedresnet": PretrainedResNetAutoEncoder,
    "pretrainedvit": PretrainedViTAutoEncoder,
    "pretrainedconvnext": PretrainedConvNextAutoEncoder,
}

BACKBONE_CLASSES = {
    "ematresnet": EmatResNetAutoEncoder,
    "conditionalematresnet": ConditionalEmatResNetAutoEncoder,
    "betavariational": BetaVariationalAutoEncoder,
    # Add more types as needed
}
BACKBONE_CLASSES.update(PRETRAINED_CLASSES)

AUTOCALIBRATION_CLASSES = {
    "bayesianridge": BayesianRidgeModel,
    "gaussianprocess": GaussianProcessModel,
    "randomforest": RandomForestModel,
    "multitasklasso": MultiTaskLassoModel,
    "linearregression": LinearRegressionModel,  # Assuming you have a LinearRegressionModel defined
    # Add more types as needed
}

EXPERIMENT_CLASSES = {
    "emlichheimnoisecleaning": EmlichheimNoiseCleaningModel,
}

FLOWREGIME_CLASSES = {
    "flowfeature": FlowFeatureModel,
}
