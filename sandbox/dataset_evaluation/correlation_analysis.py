"""
Script to analyze correlations in between embeddings, flow estimations, flow references,
environment temperature and injection data
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

from flowanalyzer.data.configs import (
    LoadEmatSensorDataConfig,
    LoadEmbeddingsConfig,
    LoadReferencesConfig,
)
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.data import (
    MiscData,
    load_embeddings,
    load_environment_data,
    load_flowestimations,
    load_reference_data,
)
from sandbox.dataset_evaluation.ops.utils import (
    find_overlapping_timebase,
    interp_data,
)

if __name__ == "__main__":
    # Flags
    IGNORE_FLOW_REF = False
    IGNORE_OIL = True
    PLOT_CHANNEL_FIGURES = False

    # Define the sensor, separator IDs and hyper parameters
    sensor_id = "rofm-emat-n01-0008"
    separator_id = "LCU_Foster_Separator_801"
    environment_dataset = "july2025"
    start_time = "2025-07-01 12:00:00"
    stop_time = "2025-07-30 12:00:00"
    full_embeddings = True

    # Instantiate Datastorages and Configurations
    environment_base_path = "./data/environment"
    result_base_path = os.getenv("OUTPUT_DATA_LOCATION")
    reference_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")

    data_path = get_joined_path(environment_base_path, [separator_id])
    environment_storage = create_data_storage(data_path)

    data_path = get_joined_path(reference_base_path, [separator_id, "pipeline_results"])
    reference_storage = create_data_storage(data_path)
    reference_config = LoadReferencesConfig(
        reference_file_pattern="Foster",
    )

    data_path = get_joined_path(result_base_path, [sensor_id, separator_id])
    result_storage = create_data_storage(data_path)
    embedding_config = LoadEmbeddingsConfig(
        start_time=start_time,
        stop_time=stop_time,
        filter_string="mux_config",
        file_extension=".hdf5",
        use_full_embeddings=full_embeddings,
    )
    emat_sensor_config = LoadEmatSensorDataConfig()

    # Load data for emebddings, estimation, reference flow and enviroment
    embeddings = load_embeddings(result_storage, embedding_config)

    if not IGNORE_FLOW_REF:
        reference_data = load_reference_data(
            reference_storage=reference_storage,
            config=reference_config,
            embeddings_loaded=embeddings,
        )

    environment_data = load_environment_data(
        data_storage=environment_storage,
        sub_directory=Path(*[environment_dataset]),
        embeddings_loaded=embeddings,
        config=reference_config,
    )

    flowestimation_data = load_flowestimations(result_storage, config=embedding_config)

    if IGNORE_OIL:
        flowestimation_data.pop("oil", None)
        if not IGNORE_FLOW_REF:
            reference_data.pop("oil", None)

    # create MiscData objects
    embedding_data = MiscData(
        timestamps=np.array([emb.timestamp for emb in embeddings]),
        values=np.array([emb.embedding_data.reshape(-1) for emb in embeddings]),
    )
    channel_num = embeddings[0].embedding_data.shape[0]
    channel_len = embeddings[0].embedding_data.shape[1]

    if not IGNORE_FLOW_REF:
        for phase in reference_data.keys():
            reference_data[phase] = MiscData(
                timestamps=np.array([data_point.timestamp for data_point in reference_data[phase]]),
                values=np.array([data_point.flowrate for data_point in reference_data[phase]]),
            )

    for phase in flowestimation_data.keys():
        flowestimation_data[phase] = MiscData(
            timestamps=np.array(
                [data_point.timestamp for data_point in flowestimation_data[phase]]
            ),
            values=np.array([data_point.flowrate for data_point in flowestimation_data[phase]]),
        )

    # align timebase
    dt = 15 * 60
    base_time = np.arange(embedding_data.timestamps[0], embedding_data.timestamps[-1] + dt, dt)

    timestamps_list = [embedding_data.timestamps]
    timestamps_list.extend([np.squeeze(data.timestamps) for data in environment_data.values()])
    if not IGNORE_FLOW_REF:
        timestamps_list.extend([np.squeeze(data.timestamps) for data in reference_data.values()])
    timestamps_list.extend([np.squeeze(data.timestamps) for data in flowestimation_data.values()])

    base_time = find_overlapping_timebase(dt, base_time, timestamps_list)

    embedding_data.values = interp_data(embedding_data.values, embedding_data.timestamps, base_time)
    embedding_data.timestamps = base_time
    for key in environment_data.keys():
        environment_data[key].values = interp_data(
            environment_data[key].values, environment_data[key].timestamps, base_time
        )
        environment_data[key].timestamps = base_time
    if not IGNORE_FLOW_REF:
        for key in reference_data.keys():
            reference_data[key].values = interp_data(
                reference_data[key].values, reference_data[key].timestamps, base_time
            )
            reference_data[key].timestamps = base_time
    for key in flowestimation_data.keys():
        flowestimation_data[key].values = interp_data(
            flowestimation_data[key].values, flowestimation_data[key].timestamps, base_time
        )
        flowestimation_data[key].timestamps = base_time

    # summarize data to evaluate
    evaluation_dict = {}
    for key in environment_data.keys():
        evaluation_dict["env_" + key] = environment_data[key].values
    if not IGNORE_FLOW_REF:
        for key in reference_data.keys():
            evaluation_dict["flowref_" + key] = reference_data[key].values
    for key in flowestimation_data.keys():
        evaluation_dict["flowest_" + key] = flowestimation_data[key].values

    plt.figure()
    name = "embedding[0]"
    x_axis = (np.arange(embedding_data.values.shape[0]) * dt) / 3600
    ax = plt.subplot(len(evaluation_dict) + 1, 1, 1)
    ax.plot(x_axis, embedding_data.values[:, 0], label=name)
    ax.ticklabel_format(style="plain", axis="x")
    ax.legend()
    for idx, (name, eval_data) in enumerate(evaluation_dict.items()):
        ax = plt.subplot(len(evaluation_dict) + 1, 1, idx + 2)
        ax.plot(x_axis, eval_data, label=name)
        ax.legend()
        ax.ticklabel_format(style="plain", axis="x")
    ax.set_xlabel("time [h]")

    if not IGNORE_FLOW_REF:
        evaluation_dict = {
            key: value for key, value in evaluation_dict.items() if not key.startswith("flowest")
        }

    # calculate correlations between embedding values and other data
    correlation_dict = {}
    pval_threshold = 0.05
    for key, eval_data in evaluation_dict.items():
        correlation_dict[key] = {}
        correlation_dict[key]["corr"] = []
        correlation_dict[key]["pval"] = []
        for idx in range(embedding_data.values.shape[1]):
            corr, pval = pearsonr(eval_data, embedding_data.values[:, idx])
            correlation_dict[key]["pval"].append(pval)
            if pval > pval_threshold:
                correlation_dict[key]["corr"].append(0)
            else:
                correlation_dict[key]["corr"].append(corr)

    correlation_matrix = []
    for key in correlation_dict.keys():
        correlation_matrix.append(correlation_dict[key]["corr"])
    correlation_matrix = np.array(correlation_matrix)
    y_labels = list(correlation_dict.keys())
    x_labels = list(range(1, embedding_data.values.shape[1] + 1))
    plt.figure(figsize=(10, 6))
    plt.imshow(
        np.abs(correlation_matrix), aspect="auto", cmap="jet", vmin=0, vmax=1, interpolation="none"
    )
    plt.colorbar(label="Correlation coefficient")
    plt.xticks(x_labels[::100], x_labels[::100], rotation=45, ha="right")
    plt.yticks(np.arange(len(y_labels)), y_labels)
    plt.xlabel("measurement index")
    plt.title("Correlation matrix between embeddings and other data souces")
    plt.tight_layout()
    if PLOT_CHANNEL_FIGURES:
        x_labels = list(range(1, channel_len + 1))
        for chn_idx, channel_name in enumerate(emat_sensor_config.measurements_to_load):
            plt.figure(figsize=(10, 6))
            plt.imshow(
                np.abs(correlation_matrix[:, chn_idx * channel_len : (chn_idx + 1) * channel_len]),
                aspect="auto",
                cmap="jet",
                vmin=0,
                vmax=1,
                interpolation="none",
            )
            plt.colorbar(label="Correlation coefficient")
            plt.xticks(x_labels[::10], x_labels[::10], rotation=45, ha="right")
            plt.yticks(np.arange(len(y_labels)), y_labels)
            plt.xlabel("measurement index")
            plt.title(f"Correlation matrix for channel {channel_name}")
            plt.tight_layout()

    # show only rows with high correlation
    corr_th = 0.5
    high_correlation_idx = np.squeeze(
        np.argwhere(np.max(np.abs(correlation_matrix), axis=0) > corr_th)
    )
    plt.figure(figsize=(10, 6))
    plt.imshow(
        np.squeeze(np.abs(correlation_matrix[:, high_correlation_idx])),
        aspect="auto",
        cmap="jet",
        vmin=0,
        vmax=1,
        interpolation="none",
    )
    plt.colorbar(label="Correlation coefficient")
    plt.xticks(np.arange(len(high_correlation_idx)), high_correlation_idx, rotation=45, ha="right")
    plt.yticks(np.arange(len(y_labels)), y_labels)
    plt.title(f"Correlation matrix for rows with correllation larger than {corr_th}")
    plt.xlabel("measurement index")
    plt.tight_layout()

    # show correlations between flow estimations and other data
    evaluation_dict = {}
    for key in environment_data.keys():
        evaluation_dict["env_" + key] = environment_data[key].values
    if not IGNORE_FLOW_REF:
        for key in reference_data.keys():
            evaluation_dict["flowref_" + key] = reference_data[key].values

    plt.figure()
    for i, (phase, flowestimation) in enumerate(flowestimation_data.items()):
        correlation_dict = {}
        for key, eval_data in evaluation_dict.items():
            correlation_dict[key] = {}
            corr, pval = pearsonr(eval_data, flowestimation.values)
            if pval < pval_threshold:
                correlation_dict[key]["corr"] = corr
            else:
                correlation_dict[key]["corr"] = 0
            correlation_dict[key]["pval"] = pval

        x_labels = list(correlation_dict.keys())
        plt.subplot(1, len(flowestimation_data), i + 1)
        plt.bar(
            range(len(x_labels)),
            np.abs([correlation_dict[key]["corr"] for key in x_labels]),
            tick_label=x_labels,
        )
        plt.ylim(0, 1)
        plt.title(f"Correlation matrix {phase} flowestimation and other data souces")
        plt.tight_layout()

    plt.show()
