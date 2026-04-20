"""A module to manage global filenames and directory names for FlowAnalyzer."""


class Filenames:
    """
    A class to manage filenames for FlowAnalyzer.
    """

    aggregation_parameters: str = "aggregation_parameters.npy"
    preprocessing_parameters: str = "preprocessing_parameters.npy"
    temperature_correction: str = "temperature_correction_model.npy"
    normalization_parameters_embedding: str = "embedding_normalization_parameters.npy"
    normalization_parameters_flow: str = "flow_normalization_parameters.npy"
    normalization_parameters: str = "normalization_parameters.npy"
    postprocessing_parameters_embedding: str = "postprocessing_parameters_embedding.npy"
    loading_routine: str = "loading_routine.json"
    cleaning_routine: str = "cleaning_routine.json"
    sampling_routine: str = "sampling_routine.json"
    load_embedding_routine: str = "load_embedding_routine.json"
    aggregation_routine: str = "aggregation_routine.json"
    preprocessing_routine: str = "preprocessing_routine.json"
    model_parameters: str = "param.npy"
    encoder_weights: str = "encoder.pth"
    decoder_weights: str = "decoder.pth"
    autocalibration_model: str = "autocalibration_model.npy"
    outlier_detection_model: str = "outlier_detection_model.npy"
    evaluation_metrics: str = "evaluation_metrics.hdf5"
    flow_estimations: str = "flow_estimations.hdf5"
    benchmark_results: str = "benchmark_results.hdf5"
    benchmark_plots: str = "benchmark_plots.png"
    processed_files_table: str = "processed_files.parquet"
    mlflow_model_file: str = "model.pth"
    dataset_metadata: str = "metadata.json"
    emlichheim_transfer_function: str = "emlichheim_transfer_function.npy"
    onnx_encoder: str = "encoder.onnx"
    onnx_decoder: str = "decoder.onnx"
    onnx_validation_report: str = "validation_report.json"
    onnx_embedding_equality_matrix: str = "embedding_equality_matrix.png"
    onnx_embedding_differences_histogram: str = "embedding_differences_histogram.png"
    onnx_reconstructed_bscan_differences_histogram: str = (
        "reconstructed_bscan_differences_histogram.png"
    )
    mpf_loop_references: str = "mpfloop_reference.csv"
    camera_references: str = "camera_reference.csv"


class Dirnames:
    """
    A class to manage directory names for FlowAnalyzer.
    """

    mlflow_artifact: str = "artifacts"
    mlflow_artifact_data: str = "data"
    job_history: str = "_job_history"
    iq_cleaned: str = "cleaned_iq"
    sensor_cleaned: str = "cleaned_sensor_data"
    cleaned_reference: str = "cleaned_reference"
    cleaned_gaslift: str = "cleaned_gaslift"
    cleaned_welltest: str = "cleaned_welltest"
    wells: str = "wells"
    separators: str = "separators"
    embedding: str = "embeddings"
    flows: str = "flows"
    full_embedding: str = "full_embeddings"
    sensor_configurations: str = "sensor_configurations"
    autocalibration_model: str = "autocalibration_model"
    reference_raw: str = "raw_reference"
    benchmark: str = "model_benchmark"
    emlichheim_parameters: str = "emlichheim_parameters"
    parameters: str = "parameters"
    routines: str = "routines"
    evaluation: str = "evaluation"
    test_dataset: str = "test"
    validation_dataset: str = "val"
    train_dataset: str = "train"
    onnx_export: str = "onnx_export"
    torch_onnx_benchmark: str = "benchmark_results"
    encoder_benchmark: str = "encoder"
    decoder_benchmark: str = "decoder"
    onnx_embedding_validation: str = "embedding_validation"
    onnx_reconstructed_bscan_validation: str = "reconstructed_bscan_validation"
    laboratory_reference: str = "laboratory_reference"
    camera_subdir: str = "camera"
    mpfloop_subdir: str = "mpfloop"

    @staticmethod
    def temp_run(run_id: str) -> str:
        """
        Returns temporary run directory name for a given run_id.
        Run_id is truncated to first 8 characters.

        Args:
            run_id (str): The unique identifier for the run.
        """
        return f"tmp_{run_id[0:8]}"


class Jobnames:
    """
    A class to manage job names for FlowAnalyzer.
    """

    fp_model_onnx_export: str = "90_job_model_to_onnx_conversion"
    fingerprint_fitting: str = "00_job_fingerprint_fitting"
    fingerprint_inference: str = "01_job_fingerprint_inference"
    preprocess_field_process_data: str = "10_job_preprocess_field_process_data"
    preprocess_welltest: str = "11_job_preprocess_welltest"
    autocalibration_train: str = "20_job_autocalibration_train"
    autocalibration_test: str = "21_job_autocalibration_test"
    autocalibration_inference: str = "22_job_autocalibration_inference"
    dataset_generation: str = "50_job_dataset_generation"
    backbone_training: str = "51_job_backbone_training"
    register_pretrained_backbone: str = "52_job_register_pretrained_backbone"
    emlichheim_fitting: str = "70_job_exp_emlichheim_fitting"
    emlichheim_inference: str = "71_job_exp_emlichheim_inference"
    datahandler_emulation: str = "60_job_datahandler_emulation"
    flowfeature_fitting: str = "61_job_flowfeature_fitting"
    flowfeature_inference: str = "62_job_flowfeature_inference"
