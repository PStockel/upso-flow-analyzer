"""
Script to evaluate dataset with embeddings and separator reference data.
"""

import os
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from flowanalyzer.data.configs import EmatSensorFilesConfig


from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from flowanalyzer.utils.filenames import Jobnames
from sandbox.dataset_evaluation.ops.data import (
    load_features,
)
from sandbox.dataset_evaluation.ops.utils import get_datetime



if __name__ == "__main__":
    sensor_id = "rofm-n01-0006"
    experiment_id = "LCU_Foster_Separator_801"  # "LCU_Foster_2_28H"

    emulated = True


    start_time = "2025-09-03 00:00:00"
    stop_time = "2025-09-04 00:00:00"

    feature_selection: list[str] = [  # noqa: RUF012
        "DopplerVelocity",
        "GasVoidFraction_Dir",
        "DirectSignalAmplitudesArray",
    ]

    if emulated:
        input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
        data_path = get_joined_path(base_path=input_base_path, 
                                    subfolders=[sensor_id, experiment_id])
        sub_directory = Path(
            *[
                Jobnames.datahandler_emulation,
            ]
        )
    else:
        input_base_path = os.getenv("INPUT_DATA_LOCATION")
        data_path = get_joined_path(base_path=input_base_path, 
                                    subfolders=[sensor_id,"res" , experiment_id])
        sub_directory = ""

    feature_storage = create_data_storage(data_path)
    feature_config = EmatSensorFilesConfig(
        start_time=start_time,
        stop_time=stop_time,
        filter_string="mux_config",
        file_extension=".hdf5",
    )

    features = load_features(data_storage=feature_storage, 
                             config=feature_config, 
                             feature_selection=feature_selection, 
                             sub_directory=sub_directory)

    feature_timestamps = [f.timestamp for f in features]

    print("Loaded features:", len(features))


    feature_dict = {}    
    for feature_name in feature_selection:
        if features[0].feature_dict[feature_name].ndim>1:
            feature_array = np.concatenate(
                [f.feature_dict[feature_name] for f in features if feature_name in f.feature_dict],
                axis=1
            ).T
        else:
            feature_array = np.array(
                [f.feature_dict[feature_name] for f in features if feature_name in f.feature_dict]
            )
        feature_dict[feature_name] = feature_array

    for feature_name, feature_array in feature_dict.items():
        plt.figure()
        if feature_array.ndim > 1:

            bscan_len = int(feature_array.shape[0]/len(feature_timestamps))
            dt =np.diff(feature_timestamps).mean()/bscan_len
            ascan_timestamps = (np.reshape(np.arange(bscan_len)*dt,
                      (1,-1)) + np.reshape(np.array(feature_timestamps), (-1,1)))
            ascan_timestamps = np.reshape(ascan_timestamps, (-1,))

            ascan_timestamps = ascan_timestamps[::10]
            feature_array = feature_array[::10,:]
            for dim in range(5):

                plt.plot(
                    get_datetime(ascan_timestamps),
                    np.squeeze(feature_array[:, dim]),
                    label=f"{feature_name}_dim{dim}",
                )

            plt.figure()
            plt.plot(
                get_datetime(ascan_timestamps),feature_array[:, 0],
                label=f"{feature_name}_dim0")
            plt.figure()
            plt.plot(
                get_datetime(ascan_timestamps),feature_array[:, 1],
                label=f"{feature_name}_dim1")
        else:
            plt.plot(
                get_datetime(feature_timestamps), np.squeeze(feature_array),
                label=feature_name,
            )
        date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
        plt.gca().xaxis.set_major_formatter(date_format)
        plt.gca().set_xlabel("Time")
        plt.gca().set_title(feature_name)
        plt.gca().legend()

    plt.show()