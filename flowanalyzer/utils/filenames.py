"""A module to manage global filenames and directory names for FlowAnalyzer."""


class Filenames:
    """
    A class to manage filenames for FlowAnalyzer.
    """

    preprocessing_parameters: str = "preprocessing_parameters.npy"
    normalization_parameters: str = "normalization_parameters.npy"
    postprocessing_parameters: str = "postprocessing_parameters.npy"
    model_parameters: str = "param.npy"
    encoder_weights: str = "encoder.pth"
    decoder_weights: str = "decoder.pth"
    autocalibration_model: str = "autocalibration_model.npy"
    evaluation_metrics: str = "evaluation_metrics.hdf5"
    flow_estimations: str = "flow_estimations.hdf5"
    evaluation_metrics: str = "evaluation_metrics.hdf5"
    flow_estimations: str = "flow_estimations.hdf5"
    benchmark_results: str = "benchmark_results.hdf5"
    benchmark_plots: str = "benchmark_plots.png"
    processed_files_json: str = "processed_files.json"
    mlflow_model_file: str = "model.pth"


class Dirnames:
    """
    A class to manage directory names for FlowAnalyzer.
    """

    mlflow_artifact: str = "artifacts"
    mlflow_artifact_data: str = "data"
    job_history: str = "_job_history"
    iq_cleaned: str = "cleaned_iq"
    reference_cleaned: str = "cleaned_reference"
    parameters: str = "embedding_parameters"
    embedding: str = "embeddings"
    embedding_postprocessed: str = "postprocessed_embeddings"
    full_embedding: str = "full_embeddings"
    autocalibration_parameters: str = "autocalibration_parameters"
    sensor_configurations: str = "sensor_configurations"
    sensor_configurations: str = "sensor_configurations"
    autocalibration_model: str = "autocalibration_model"
    reference_raw: str = "raw_reference"
    benchmark: str = "model_benchmark"


class Jobnames:
    """
    A class to manage job names for FlowAnalyzer.
    """

    preprocessing_train: str = "00_job_preprocessing_train"
    encoder_train: str = "01_job_encoder_train"
    postprocessing_train: str = "02_job_postprocessing_train"
    inference: str = "03_job_inference"
    preprocess_reference: str = "10_job_preprocess_reference"
    autocalibration_train: str = "20_job_autocalibration_train"
    autocalibration_test: str = "21_job_autocalibration_test"
    autocalibration_inference: str = "22_job_autocalibration_inference"
    model_benchmark: str = "40_job_model_benchmarking"
