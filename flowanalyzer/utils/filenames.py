"""A module to manage global filenames and directory names for FlowAnalyzer."""


class Filenames:
    """
    A class to manage filenames for FlowAnalyzer.
    """

    normalization_parameters: str = "normalization_parameters.npy"
    postprocessing_parameters: str = "postprocessing_parameters.npy"
    model_parameters: str = "param.npy"
    encoder_weights: str = "encoder.pth"
    autocalibration_model: str = "autocalibration_model.pth"


class Dirnames:
    """
    A class to manage directory names for FlowAnalyzer.
    """

    model: str = "model"
    reference: str = "01_raw_separator"
    iq_raw: str = "00_raw_iq"
    iq_cleaned: str = "10_cleaned_iq"
    embedding: str = "20_embeddings"
    autocalibration: str = "30_autocalibration"
