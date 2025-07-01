"""A module to manage global filenames and directory names for FlowAnalyzer."""


class Filenames:
    """
    A class to manage filenames for FlowAnalyzer.
    """

    model_parameters: str = "param.npy"
    encoder_weights: str = "encoder.pth"


class Dirnames:
    """
    A class to manage directory names for FlowAnalyzer.
    """

    model: str = "model"
    iq_raw: str = "00_raw_iq"
    iq_cleaned: str = "10_cleaned_iq"
    embedding: str = "20_embeddings"
    autocalibration: str = "30_autocalibration"
