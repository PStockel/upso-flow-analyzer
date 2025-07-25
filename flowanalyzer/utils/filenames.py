"""A module to manage global filenames and directory names for FlowAnalyzer."""


class Filenames:
    """
    A class to manage filenames for FlowAnalyzer.
    """

    normalization_parameters: str = "normalization_parameters.npy"
    postprocessing_parameters: str = "postprocessing_parameters.npy"
    model_parameters: str = "param.npy"
    encoder_weights: str = "encoder.pth"
    decoder_weights: str = "decoder.pth"
    autocalibration_model: str = "autocalibration_model.npy"
    autocalibration_preprocessing_parameters: str = "autocalibration_preprocessing_parameters.npy"
    autocalibration_normalization_parameters: str = "autocalibration_normalization_parameters.npy"


class Dirnames:
    """
    A class to manage directory names for FlowAnalyzer.
    """

    model: str = "model"
    reference: str = "01_raw_separator"
    iq_raw: str = "00_raw_iq"
    iq_cleaned: str = "10_cleaned_iq"
    embedding: str = "20_embeddings"
    embedding_postprocessed: str = "21_postprocessed_embeddings"
    full_embedding: str = "21_full_embeddings"
    autocalibration: str = "30_autocalibration"
    autocalibration_model: str = "autocalibration_model"
    reference_raw: str = "01_raw_reference"
    reference_cleaned: str = "11_cleaned_reference"
