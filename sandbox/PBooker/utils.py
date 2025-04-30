import h5py
from azureml.core import Workspace
from azure.identity import DefaultAzureCredential
from azureml.core import Workspace, Dataset, Datastore

import fsspec
from enum import IntEnum  # this is used for conveniently handling waveform data types
from scipy.signal import resample_poly
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import re
import os
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
import pickle
from scipy.stats import pearsonr
import cv2


def download_from_azure_blob(folder_name: str, file_name: str) -> np.ndarray:
    """
    Download data from Azure blob storage.

    Args:
        folder_name (str): name of the subfolder in Azure blob storage container
        file_name (str): name of the file in Azure blod storage container

    Returns:
        data (np.ndarray)
    """

    fs = connect_to_az_filesystem()

    # for file in files:
    with fs.open(
        f"az://flowanalyzer-data-archive-250206/{folder_name}/{file_name}.pkl", "rb"
    ) as f:
        return pickle.load(f)


def upload_to_azure_blob(data: np.ndarray, folder_name: str, file_name: str) -> None:
    """
    Download data from Azure blob storage.

    Args:
        folder_name (str): name of the subfolder in Azure blob storage container
        file_name (str): name of the file in Azure blod storage container

    Returns:
        None
    """

    fs = connect_to_az_filesystem()

    path = f"az://flowanalyzer-data-archive-250206/{folder_name}/{file_name}.pkl"
    local_path = "./tmp"  # Save locally first
    local_file = os.path.join(local_path, f"{file_name}.pkl")

    os.makedirs(local_path, exist_ok=True)

    with open(local_file, "wb") as f:  # open a text file
        pickle.dump(data, f)

    # Upload to Azure
    fs.put(local_file, path)

    os.remove(local_file)


def load_separator_data(
    container_name: str,
    filename: str = "training_set",
    column: str = "Meter Total",
    gradient: bool = True,
):
    """
    Loads the field reference data from Azure Blob storage.

    Args:
        container_name (str): name of the Azure blob storage container
        file_name (str): name of the file in Azure blod storage container
        column (str): name of the column in Azure blod storage container
        gradient (bool): flag if gradient of separator is computed

    Returns:
        separator_times (list), separator_values (list)
    """

    # # example how to use this file below
    fs = connect_to_az_filesystem()

    csv_files = [
        f"az://{file}" for file in fs.glob(f"az://{container_name}/*{filename}.csv")
    ]

    separator_data_dict = {}
    times = []
    flow_rates = []

    for file in csv_files:
        with fs.open(file, "rb") as f:
            separator_data = pd.read_csv(f)
            time_ = separator_data["Unix_Timestamp"].to_numpy().astype(float)
            times.append(time_)
            flow_rates.append(separator_data[column].to_numpy())

    water_times = np.array(times[2] + 6 * 3600)
    oil_times = np.array(times[1] + 6 * 3600)
    gas_times = np.array(times[0] + 6 * 3600)

    if gradient:
        water_volume = np.diff(flow_rates[2], prepend=0)
        oil_volume = np.diff(flow_rates[1], prepend=0)
        gas_volume = np.diff(flow_rates[0], prepend=0)
    else:
        water_volume = flow_rates[2]
        oil_volume = flow_rates[1]
        gas_volume = flow_rates[0]

    return [water_times, oil_times, gas_times], [water_volume, oil_volume, gas_volume]


def load_field_and_separator_data(
    container_name: str, start_idx: int, stop_idx: int
) -> tuple:
    """
    Loads the field data.

    Args:
        container_name (str): name of the Azure blob storage container
        start_idx (int): index of first file to load
        stop_idx (int): index of last file to load

    Returns:
        bscan_times (list), IQs (list)
    """

    _bscan_times, IQs = load_field_data(container_name, start_idx, stop_idx)
    _bscan_times = np.array(_bscan_times)

    time_of_first_measurement = _bscan_times[0]
    time_of_last_measurement = (
        _bscan_times[-1] + 3 * 60
    )  # Add three minutes to account for at least residual bscan

    bscan_times = _bscan_times - time_of_first_measurement
    bscan_data = [bscan_times, IQs]

    separator_times, values = load_separator_data(container_name)

    water_volume = values[0]
    oil_volume = values[1]
    gas_volume = values[2]

    water_times = separator_times[0]
    oil_times = separator_times[1]
    gas_times = separator_times[2]

    water_volume = water_volume[
        (water_times >= time_of_first_measurement)
        & (water_times < time_of_last_measurement)
    ]
    oil_volume = oil_volume[
        (oil_times >= time_of_first_measurement)
        & (oil_times < time_of_last_measurement)
    ]
    gas_volume = gas_volume[
        (gas_times >= time_of_first_measurement)
        & (gas_times < time_of_last_measurement)
    ]

    water_times = water_times[
        (water_times >= time_of_first_measurement)
        & (water_times < time_of_last_measurement)
    ]
    oil_times = oil_times[
        (oil_times >= time_of_first_measurement)
        & (oil_times < time_of_last_measurement)
    ]
    gas_times = gas_times[
        (gas_times >= time_of_first_measurement)
        & (gas_times < time_of_last_measurement)
    ]

    # Subtract time_of_first_measurement value
    water_times = water_times - time_of_first_measurement
    oil_times = oil_times - time_of_first_measurement
    gas_times = gas_times - time_of_first_measurement

    separator_data = [
        [water_times, oil_times, gas_times],
        [water_volume, oil_volume, gas_volume],
    ]

    return (
        bscan_data,
        separator_data,
        time_of_first_measurement,
        time_of_last_measurement,
    )


def load_field_data(container_name: str, start_idx: int, stop_idx: int) -> tuple:
    """
    Loads the field data

    Args:
        container_name (str): name of the Azure blob storage container
        start_idx (int): index of first file to load
        stop_idx (int): index of last file to load

    Returns:
        bscan_times (list), IQs (list)
    """

    # # example how to use this file below
    fs = connect_to_az_filesystem()

    # Gets all logfiles in my container
    all_files = get_log_files_from_container(
        fs, container_name=container_name, prefix="202412*"
    )

    num_of_data = 10 * 55 * (stop_idx - start_idx)

    IQs = [None] * num_of_data
    bscan_times = [None] * num_of_data

    index = 0

    for filename_idx, filename in enumerate(all_files[start_idx:stop_idx]):
        with fs.open(filename, "rb") as azure_log_file:
            with h5py.File(azure_log_file, "r") as log_file:
                state_data = log_file["state_data"]

                for key in list(state_data.keys()):
                    current_state_data = state_data[key]

                    IQs[index : index + current_state_data.shape[0]] = (
                        current_state_data[()]
                        .view(dtype=">i2")
                        .astype(dtype=float)
                        .view(dtype=complex)
                    )

                    timestamp = current_state_data.attrs["timestamp"]
                    bscan_times[index : index + current_state_data.shape[0]] = [
                        timestamp for idx in range(current_state_data.shape[0])
                    ]

                    index += current_state_data.shape[0]

    return bscan_times, IQs


def sort_files_by_timestamp(file_list: list) -> list:
    """
    Sorts a list of files based on the timestamp encoded in their names.

    Args:
        file_list (list): List of filenames with timestamps in the format `_YYYYMMDD_HHMMSS_fff.hdf5`

    Returns:
        Sorted list of filenames from earliest to latest (list).
    """

    # Sort files using the extracted timestamp
    return sorted(file_list, key=extract_timestamp)


def connect_to_az_filesystem() -> fsspec.AbstractFileSystem:
    """
    Connect to workspace and its default blobstorage and return the filesystem.

    Args:

    Returns:
        Azure Filesystem (fsspec.AbstractFileSystem)
    """

    workspace = Workspace.from_config()
    credential = DefaultAzureCredential()
    datastore = workspace.get_default_datastore()

    # Get the blob storage connection string
    account_name = datastore.account_name
    account_key = datastore.account_key

    # Create the fsspec file system for Azure
    fs = fsspec.filesystem("az", account_name=account_name, account_key=account_key)

    return fs


def get_log_files_from_container(
    fs: fsspec.AbstractFileSystem, container_name: str, prefix: str = ""
) -> list:
    """
    Return files orderd by timestamp.

    Args:
        fs (fsspec.AbstractFileSystem): Filesystem connected to Azure Blob Storage
        container_name (str): Name of container in Blobstorage
        sub_folder (str, optional): Eventual subfolder in container. Defaults to ""

    Returns:
        _description_ (list)
    """

    files = fs.glob(f"az://{container_name}/{prefix}/*.hdf5")
    return [f"az://{file}" for file in sort_files_by_timestamp(files)]


def get_iq_data_from_log_file(
    logfile: h5py.File,
    sensor: int,
    superloop: int,
    state: int,
    timeslot: int,
    direction="COMPLEX_IQ_FORWARD",
):
    """
    Retrieves complex IQ data from file.

    Args:
        logfile (h5py.File): File from which data is retrieved
        sensor (int): Sensor to retrieve data from
        superloop (int): Superloop to retrieve data from
        state (int): State to retrieve data from
        timeslot (int): Timeslot to retrieve data from
        direction (str): Direction to retrieve data from

    Returns:
        _description_ (list)
    """

    index_mapping = read_out_log_file(logfile)
    data_index = index_mapping[state][timeslot][sensor][direction]

    return load_iq_data(logfile, superloop, state, data_index)


def extract_timestamp(
    file_name, timestamp_pattern=re.compile(r"_(\d{8}_\d{6}_\d{3})\.hdf5$")
):
    """
    Retrieves complex IQ data from file.

    Args:
        file_name (str): name of the file in Azure blod storage container

    Returns:
        _description_ (list)
    """

    match = timestamp_pattern.search(file_name)
    if match:
        # Convert the timestamp to a datetime object for comparison
        timestamp_str = match.group(1)
        return datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S_%f")
    else:
        # If no match is found, consider it as a minimal date to sort it at the beginning
        return datetime.min


def norm_from_zero_to_one(
    array: np.ndarray, min_val: float, max_val: float
) -> np.ndarray:
    """
    Rescale the input array between min_val and max_val.

    Args:
        array (np.ndarray): input array to be rescaled
        min_val (float): floor value of rescaled array
        max_val (float): ceiling value of rescaled array

    Returns:
        rescaled array (np.ndarray)
    """

    return (array - min_val) / (max_val - min_val)


def inflate_X_vals(X_time: list, X_vals: list, ascans_per_bscan: int) -> tuple:
    """
    Cuts the input bscans into smaller bscans with length ascans_per_bscan.

    Args:
        X_time (np.ndarray): input timestamps
        X_vals (np.ndarray): input values
        ascans_per_bscan (int): number of ascans of new bscans

    Returns:
        tuple (list)
    """

    # Initialize new arrays for time, values and configuration
    X_time_new = []
    X_vals_new = []
    configuration = []

    for val_idx, X_val in enumerate(
        X_vals
    ):  # Loop through X_vals, 1 ... 55, 1 ... 55, ...
        # Get shape of current entry, i.e., 3200, 2780 or 1200
        shape = X_val.shape[0]

        # Number of pieces that bscan is broken down, i.e. integer division. Modulo will be neglected
        num_of_pieces = shape // ascans_per_bscan

        for piece_idx in range(
            num_of_pieces
        ):  # Loop through new pieces of current X_val
            current_piece = slice(
                piece_idx * ascans_per_bscan, (piece_idx + 1) * ascans_per_bscan
            )  # Slice of current piece

            X_time_new.append(X_time[val_idx] + piece_idx * 60 / num_of_pieces)
            X_vals_new.append(X_val[current_piece, :])
            configuration.append(val_idx % 55)

    configuration = [
        x[1] for x in sorted(list(zip(X_time_new, configuration)), key=lambda x: x[0])
    ]
    X_vals_new = [
        x[1] for x in sorted(list(zip(X_time_new, X_vals_new)), key=lambda x: x[0])
    ]
    X_time_new = np.sort(X_time_new)

    return X_time_new, X_vals_new, configuration


def get_resnet(seed: int = 100) -> nn.Module:
    """
    Construct a ResNet50 network with random seed.

    Args:
        seed (int): seed of random initialization (optionally)

    Returns:
        resnet (nn.Module), preprocess (torchvision.transforms), device (torch.device)
    """

    # Set manual seed (optional)
    torch.manual_seed(seed)

    # Define the device: "cuda" if GPU is available, else "cpu"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize pretrained ResNet model in evaluation mode
    resnet = torchvision.models.resnet50(weights="DEFAULT").to(device)
    resnet.eval()  # Freeze weights

    # Initialize normalization for ResNet model
    preprocess = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )

    return resnet, preprocess, device


def embed(
    X_time: np.ndarray,
    X_vals: np.ndarray,
    y_time: list,
    y_vals: list,
    configuration: list,
    sensor_coupling: float,
    min_val: float,
    max_val: float,
) -> np.ndarray:
    """
    Embeds the X and y data with ResNet50 network.

    Args:
        X_time (np.ndarray): input timestamps
        X_vals (np.ndarray): input values
        y_time (list): target timestamps
        y_vals (list): target values
        sensor_coupling (float): coupling factor of sensor
        min_val (float): normalization range (min)
        max_val (float): normalization range(max)

    Returns:
        _X_vals (np.ndarray)
    """

    # Construct ResNet network
    resnet, preprocess, device = get_resnet()

    # Number of values to embed
    num_of_vals = len(X_vals)

    # Calculate embedding vector
    X_vals_embedded = np.empty(
        (num_of_vals, resnet.fc.out_features + 1)
    )  # Add one to last dimension to account for configuration_idx

    for val_idx in range(num_of_vals):
        current_X_vals = np.copy(X_vals[val_idx])

        # Initialize X_vals_input array
        X_vals_input = np.empty(
            (1, 3, current_X_vals.shape[0], current_X_vals.shape[1] - 10)
        )  # -10 to cut out the first 10 values due to noise

        # Normalize data to sensor coupling, i.e., coupling factor
        current_X_vals *= sensor_coupling

        # Subtract mean value, i.e., DC-block
        current_X_vals -= np.mean(current_X_vals, axis=0)

        # Normalize to small range around 0 to 1
        X_vals_input[0, 0, :, :] = norm_from_zero_to_one(
            np.abs(current_X_vals[:, 10:]), min_val=0, max_val=max_val
        )  # Store absolute value in dim=0
        X_vals_input[0, 1, :, :] = norm_from_zero_to_one(
            np.real(current_X_vals[:, 10:]), min_val=min_val, max_val=max_val
        )  # Store real part in dim=1
        X_vals_input[0, 2, :, :] = norm_from_zero_to_one(
            np.imag(current_X_vals[:, 10:]), min_val=min_val, max_val=max_val
        )  # Store imaginary part in dim=2

        with torch.no_grad():
            processed_batch = preprocess(
                torch.tensor(X_vals_input, dtype=torch.float, device=device)
            )

            X_vals_embedded[val_idx, :-1] = resnet(processed_batch).cpu().numpy()
            X_vals_embedded[val_idx, -1] = float(configuration[val_idx])  # %55

        # print(f'Embedding progess --- Batch {str(val_idx+1).zfill(int(np.ceil(np.log10(num_of_vals))))}/{num_of_vals}', end="\r")

    return X_vals_embedded


def segment_integration(
    X_time: np.ndarray, X_vals_embedded: np.ndarray, y_time: np.ndarray
) -> np.ndarray:
    """
    Integrate the embedding sectionwise.

    Args:
        X_time (np.ndarray): input timestamps
        X_vals_embedded (np.ndarray): input values
        y_time (list): target timestamps

    Returns:
        X_vals_embedded_integrated (np.ndarray)
    """

    X_vals_embedded_integrated = np.empty((y_time.shape[0], X_vals_embedded.shape[1]))

    for separator_measurement_idx in range(y_time.shape[0]):
        min_time = (
            0.0
            if separator_measurement_idx == 0
            else y_time[separator_measurement_idx - 1]
        )
        max_time = y_time[separator_measurement_idx]

        condition = (X_time >= min_time) & (X_time < max_time)

        current_X_time, current_X_vals_embedded = (
            X_time[condition],
            X_vals_embedded[condition],
        )
        # X_vals_embedded_integrated[separator_measurement_idx] = trapezoid(y=current_X_vals_embedded, x=current_X_time, axis=0)
        # X_vals_embedded_integrated[separator_measurement_idx] = np.mean(current_X_vals_embedded, axis=0)
        # X_vals_embedded_integrated[separator_measurement_idx] = np.sum(current_X_vals_embedded, axis=0)/current_X_vals_embedded.shape[0]
        X_vals_embedded_integrated[separator_measurement_idx] = np.trapz(
            current_X_vals_embedded, current_X_time, axis=0
        )

    return X_vals_embedded_integrated


def reduce_embedding_dims(
    X_time: np.ndarray,
    X_vals_embedded: np.ndarray,
    y_time: np.ndarray,
    y_vals: np.ndarray,
    configuration: list,
    dims_to_keep: int,
) -> np.ndarray:
    """
    Reduce the embedding vector by finding maximum correlations in all dimensions of embedding.

    Args:
        X_time (np.ndarray): input timestamps
        X_vals (np.ndarray): input values
        y_time (np.ndarray): target timestamps
        y_vals (np.ndarray): target values
        dims_to_keep (int): number of embedding dimensions to keep

    Returns:
        X_vals_embedded_reduced (np.ndarray)
    """

    initial_dims = (
        X_vals_embedded.shape[1] - 1
    )  # Subtract last entry which indicates the configuration

    X_vals_embedded_reduced = np.empty(
        (X_vals_embedded.shape[0], dims_to_keep + 1)
    )  # Add 1 for last index

    for configuration_idx in range(55):  # Loop over all possible configurations
        # print(f'Current configuration: {configuration_idx}')
        current_X_time = X_time[np.array(configuration) == configuration_idx]
        current_X_vals_embedded = X_vals_embedded[
            np.array(configuration) == configuration_idx, :-1
        ]  # Do not include last entry in integration

        X_vals_embedded_integrated = segment_integration(
            current_X_time, current_X_vals_embedded, y_time
        )

        correlation = np.empty(initial_dims)

        for dim_idx in range(initial_dims):
            statistic, pvalue = pearsonr(X_vals_embedded_integrated[:, dim_idx], y_vals)
            correlation[dim_idx] = statistic

        ffp_indices = np.argsort(np.abs(correlation))

        # sign = correlation[ffp_indices[-dims_to_keep:]]/np.abs(correlation[ffp_indices[-dims_to_keep:]])

        X_vals_embedded_reduced[
            np.array(configuration) == configuration_idx, :-1
        ] = X_vals_embedded[np.array(configuration) == configuration_idx, :][
            :, ffp_indices[-dims_to_keep:]
        ]  # * sign
        X_vals_embedded_reduced[
            np.array(configuration) == configuration_idx, -1
        ] = X_vals_embedded[
            np.array(configuration) == configuration_idx, -1
        ]  # Keep last entry

    return X_vals_embedded_reduced


def load_field_data_continuum(
    container_name: str,
    start_idx: int,
    stop_idx: int,
    configuration: int = 0,
    as_array: bool = False,
) -> tuple:
    """
    Loads the field data in a continuous fashion (only available for new config).

    Args:
        container_name (str): name of the Azure blob storage container
        start_idx (int): index of first file to load
        stop_idx (int): index of last file to load
        configuration (int): index of configuration
        as_array(bool): flag if bscan data shall be returned as array

    Returns:
        bscan_times (list), IQs (list)
    """

    # # example how to use this file below
    fs = connect_to_az_filesystem()

    # Gets all logfiles in my container
    all_files = get_log_files_from_container(
        fs, container_name=container_name, prefix="*short_config*"
    )
    # print(f'Number of all files: {len(all_files)}.')

    num_of_data = 10 * 41 * (stop_idx - start_idx)
    IQs = []

    _bscan_times = []

    for filename_idx, filename in enumerate(all_files[start_idx:stop_idx]):
        # print(f'Current filename_idx: {filename_idx}')

        with fs.open(filename, "rb") as azure_log_file:
            # print(filename)
            with h5py.File(azure_log_file, "r") as log_file:
                state_data = log_file["state_data"]
                for key in list(state_data.keys()):
                    current_state_data = state_data[key]
                    IQs.append(
                        current_state_data[()]
                        .view(dtype=">i2")
                        .astype(dtype=float)
                        .view(dtype=complex)
                    )
                    timestamp = current_state_data.attrs["timestamp"]
                    _bscan_times.append(
                        [timestamp for idx in range(current_state_data.shape[0])]
                    )

    _bscan_times = np.array(_bscan_times)

    time_of_first_measurement = _bscan_times[0, 0]
    time_of_last_measurement = (
        _bscan_times[-1, -1] + 3 * 60
    )  # Add three minutes to account for at least residual bscan

    # bscan_times = bscan_times - time_of_first_measurement
    if as_array:
        num_of_data = len(IQs) * IQs[0].shape[1]
        return np.linspace(0, num_of_data / 43.48, num_of_data), (
            np.array(IQs)[:, configuration, :, :]
        ).reshape(-1, 113)

    return _bscan_times, IQs


def embed_continuum(
    X_vals: np.ndarray,
    configuration: int,
    sensor_coupling: float,
    min_val: float,
    max_val: float,
    resnet,
    preprocess,
    device,
) -> np.ndarray:
    """
    Embed the X and y data for the continous configuration.

    Args:
        X_time (np.ndarray): input timestamps
        X_vals (np.ndarray): input values
        y_time (list): target timestamps
        y_vals (list): target values
        sensor_coupling (float): coupling factor of sensor
        min_val (float): normalization range (min)
        max_val (float): normalization range(max)

    Returns:
        _X_vals (np.ndarray)
    """

    # Number of values to embed
    num_of_vals = len(X_vals)

    # Calculate embedding vector
    X_vals_embedded = np.empty(
        (1, resnet.fc.out_features + 1)
    )  # Add one to last dimension to account for configuration_idx

    # Initialize X_vals_input array
    X_vals_input = np.empty(
        (1, 3, 224, 113 - 10)
    )  # -10 to cut out the first 10 values due to noise

    # Normalize data to sensor coupling, i.e., coupling factor
    # X_vals *= sensor_coupling

    # Subtract mean value, i.e., DC-block
    # current_X_vals -= np.mean(X_vals, axis=0)

    # Normalize to small range around 0 to 1
    X_vals_input[0, 0, :, :] = norm_from_zero_to_one(
        np.abs(X_vals[:, 10:]), min_val=0, max_val=max_val
    )  # Store absolute value in dim=0
    X_vals_input[0, 1, :, :] = norm_from_zero_to_one(
        np.real(X_vals[:, 10:]), min_val=min_val, max_val=max_val
    )  # Store real part in dim=1
    X_vals_input[0, 2, :, :] = norm_from_zero_to_one(
        np.imag(X_vals[:, 10:]), min_val=min_val, max_val=max_val
    )  # Store imaginary part in dim=2

    with torch.no_grad():
        processed_batch = preprocess(
            torch.tensor(X_vals_input, dtype=torch.float, device=device)
        )

        X_vals_embedded[0, :-1] = resnet(processed_batch).cpu().numpy()
        X_vals_embedded[0, -1] = float(configuration)  # %55

    # print(f'Embedding progess --- Batch {str(val_idx+1).zfill(int(np.ceil(np.log10(num_of_vals))))}/{num_of_vals}', end="\r")

    return X_vals_embedded


def set_hooks(resnet: nn.Module, positions: list):
    """
    Set hooks to input model after positions specified in list.

    Args:
        resnet (nn.Module): input model
        positions (list): list of positions where to set hooks

    Returns:
        activation (dict)
    """

    # Create dictionary that stores the hooks
    activation = {}

    def get_activation(name):
        """
        Helper function for register_forward_hook method.

        Args:
            name (str): name of hook

        Returns:
            hook (functional)

        """

        def hook(model: nn.Module, input: torch.tensor, output: torch.tensor) -> None:
            """
            Helper function for register_forward_hook method.

            Args:
                model (nn.model): model to set hooks to
                input (torch.tensor): input tensor
                output (torch.tensor): output tensor

            Returns:
                None
            """

            activation[name] = output.detach()

        return hook

    # Retrieve module list from resnet model
    module_list = list(resnet.modules())

    # Set hooks at every hook position from positions. Hooks are stored in activation dictionary.
    for hook_pos in positions:
        module_list[hook_pos].register_forward_hook(
            get_activation("hook_" + str(hook_pos))
        )

    return activation


def clear_image_folder(image_folder: str) -> None:
    """
    Clears png files in image_folder.

    Args:
        image_folder (str): name of image folder

    Returns:
        None
    """

    for file in os.listdir(image_folder):
        if file.endswith(".png"):
            os.remove(image_folder + "/" + file)


def create_video(image_folder, video_name) -> None:
    """
    Creates video from png files.

    Args:
        resnet (nn.Module): input model
        positions (list): list of positions where to set hooks

    Returns:
        None
    """

    images = [img for img in sorted(os.listdir(image_folder)) if img.endswith(".png")]
    frame = cv2.imread(os.path.join(image_folder, images[0]))
    height, width, layers = frame.shape

    fourcc = cv2.VideoWriter_fourcc(
        *"DIVX"
    )  # cv2.VideoWriter_fourcc(*"MP4V")#cv2.VideoWriter_fourcc(*'XVID')
    video = cv2.VideoWriter(video_name, fourcc, 15.0, (width, height))

    for count, image in enumerate(images):
        video.write(cv2.imread(os.path.join(image_folder, image)))

    cv2.destroyAllWindows()

    video.release()

    clear_image_folder(image_folder)


def create_figure(img: np.ndarray, activation: dict, name: str) -> None:
    """
    Creates and saves figure of image and hooks.

    Args:
        img (np.ndarray): RGB image of IQ data
        activation (dict): dictionary of activation hooks
        name (str): name of figure

    Returns:
        None
    """

    cmap = plt.get_cmap("Spectral_r")
    fig, ax = plt.subplots(nrows=3, ncols=2, figsize=(8, 8))

    ax[0][0].imshow(img, vmin=0, vmax=1)
    ax[0][1].imshow(
        activation["hook_1"].squeeze(0).sum(0).cpu().numpy().T,
        cmap=cmap,
        vmin=-15,
        vmax=15,
    )
    ax[1][0].imshow(
        activation["hook_5"].squeeze(0).sum(0).cpu().numpy().T,
        cmap=cmap,
        vmin=200,
        vmax=1000,
    )
    ax[1][1].imshow(
        activation["hook_33"].squeeze(0).sum(0).cpu().numpy().T,
        cmap=cmap,
        vmin=200,
        vmax=1000,
    )
    ax[2][0].imshow(
        activation["hook_69"].squeeze(0).sum(0).cpu().numpy().T,
        cmap=cmap,
        vmin=200,
        vmax=1000,
    )
    ax[2][1].imshow(
        activation["hook_121"].squeeze(0).sum(0).cpu().numpy().T,
        cmap=cmap,
        vmin=0,
        vmax=1000,
    )

    ax[0][0].title.set_text("Original EMAT data")
    ax[0][1].title.set_text("Init Conv")
    ax[1][0].title.set_text("Layer 1")
    ax[1][1].title.set_text("Layer 2")
    ax[2][0].title.set_text("Layer 3")
    ax[2][1].title.set_text("Layer 4")

    ax[0][0].set_xlabel("Sample axis")
    ax[0][1].set_xlabel("Sample axis")
    ax[1][0].set_xlabel("Sample axis")
    ax[1][1].set_xlabel("Sample axis")
    ax[2][0].set_xlabel("Sample axis")
    ax[2][1].set_xlabel("Sample axis")

    ax[0][0].set_ylabel("Scan axis")
    ax[0][1].set_ylabel("Scan axis")
    ax[1][0].set_ylabel("Scan axis")
    ax[1][1].set_ylabel("Scan axis")
    ax[2][0].set_ylabel("Scan axis")
    ax[2][1].set_ylabel("Scan axis")

    fig.savefig(name, dpi=80)

    plt.close(fig)


def visualize_activation(
    X_time: np.ndarray,
    X_vals: np.ndarray,
    input_size: int,
    sensor_coupling: float,
    max_val: float,
    min_val: float,
) -> None:
    """
    Creates a video of the activation of X_vals processed as batch of size input_size.

    Args:
        X_time (np.ndarray): time timestamps
        X_vals (np.ndarray): time values
        input_size (int): size of batch
        sensor_coupling (float): coupling factor of sensor
        max_val (float): normalization range(max)
        min_val (float): normalization range (min)

    Returns:
        None
    """

    # Construct ResNet network
    resnet, preprocess, device = get_resnet()

    # Set activation hooks at layers 5, 33, 69 and 121
    activation = set_hooks(resnet, positions=[1, 5, 33, 69, 121])

    for image_idx in range(0, X_vals.shape[0], 10):
        current_X_vals = np.copy(X_vals[image_idx : image_idx + input_size, :])

        # Initialize X_vals_input array
        X_vals_input = np.empty(
            (1, 3, current_X_vals.shape[0], current_X_vals.shape[1] - 10)
        )  # -10 to cut out the first 10 values due to noise

        # Normalize data to sensor coupling, i.e., coupling factor
        current_X_vals *= sensor_coupling

        # Subtract mean value, i.e., DC-block
        current_X_vals -= np.mean(current_X_vals, axis=0)

        # Normalize to small range around 0 to 1
        X_vals_input[0, 0, :, :] = norm_from_zero_to_one(
            np.abs(current_X_vals[:, 10:]), min_val=0, max_val=max_val
        )  # Store absolute value in dim=0
        X_vals_input[0, 1, :, :] = norm_from_zero_to_one(
            np.real(current_X_vals[:, 10:]), min_val=min_val, max_val=max_val
        )  # Store real part in dim=1
        X_vals_input[0, 2, :, :] = norm_from_zero_to_one(
            np.imag(current_X_vals[:, 10:]), min_val=min_val, max_val=max_val
        )  # Store imaginary part in dim=2

        # print(current_X_vals.shape, X_vals_input.shape, X_vals.shape)

        with torch.no_grad():
            processed_batch = preprocess(
                torch.tensor(X_vals_input, dtype=torch.float, device=device)
            )

            X_vals_embedded = resnet(processed_batch).cpu().numpy()

        img = np.moveaxis(np.copy(X_vals_input[0, :, :, :]), (0, 1), (2, 1))

        create_figure(
            img, activation, name="tmp/temp_" + str(image_idx).zfill(6) + ".png"
        )

    create_video("tmp", "video.avi")


def load_field_data_autoencoder(
    container_name: str, start_idx: int, stop_idx: int, configuration: int = 0
) -> tuple:
    """
    Loads the field data in a continuous fashion (only available for new config).

    Args:
        container_name (str): name of the Azure blob storage container
        start_idx (int): index of first file to load
        stop_idx (int): index of last file to load
        configuration (int): index of configuration

    Returns:
        bscan_times (list), IQs (list)
    """

    # # example how to use this file below
    fs = connect_to_az_filesystem()

    # Gets all logfiles in my container
    all_files = get_log_files_from_container(
        fs, container_name=container_name, prefix="*short_config*"
    )
    # print(f'Number of all files: {len(all_files[start_idx:stop_idx])}.')

    num_of_data = 10 * (stop_idx - start_idx)
    bscan_values = np.empty((num_of_data * 2608, 113), dtype=complex)
    bscan_times = np.empty(num_of_data)

    min_idx = 0
    max_idx = 2608
    data_idx = 0

    for filename_idx, filename in enumerate(all_files[start_idx:stop_idx]):
        print(
            f"Current file loading progess --- File {str(filename_idx+1)}/{len(all_files[start_idx:stop_idx])}",
            end="\r",
        )

        with fs.open(filename, "rb") as azure_log_file:
            with h5py.File(azure_log_file, "r") as log_file:
                state_data = log_file["state_data"]

                for key in list(state_data.keys()):
                    current_state_data = state_data[key]
                    current_bscan = (
                        (current_state_data[()])[configuration]
                        .view(dtype=">i2")
                        .astype(dtype=float)
                        .view(dtype=complex)
                    )
                    current_timestamp = current_state_data.attrs["timestamp"]

                    bscan_values[min_idx:max_idx] = current_bscan
                    bscan_times[data_idx] = current_timestamp

                    min_idx += current_bscan.shape[0]
                    max_idx += current_bscan.shape[0]
                    data_idx += 1

    sampling_freq = (2608 * (bscan_times.shape[0] - 1)) / (
        bscan_times[-1] - bscan_times[0]
    )  # -1 is important due to fencepost error

    print(f"Sampling frequency is: {sampling_freq}")

    return (
        np.linspace(0, (num_of_data * 2608) / sampling_freq, num_of_data * 2608),
        bscan_values,
        bscan_times[0],
    )
