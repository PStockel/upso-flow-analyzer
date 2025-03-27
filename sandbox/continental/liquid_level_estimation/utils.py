import h5py
from azureml.core import Workspace
from azure.identity import DefaultAzureCredential

import fsspec
from enum import IntEnum  # this is used for conveniently handling waveform data types
from scipy.signal import resample_poly
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import re
import os
import pandas as pd

def load_data(container_name, start_idx, stop_idx):
    

    # # example how to use this file below
    fs = connect_to_az_filesystem()
    
    # Gets all logfiles in my container
    all_files = get_log_files_from_container(fs, container_name=container_name, prefix="*short_config*")

    num_of_data = 10*41*(stop_idx - start_idx)
    IQs = []

    _bscan_times = []


    index = 0
    print(type(all_files[0]))

    file_idx=0
    for filename_idx, filename in enumerate(all_files[start_idx:stop_idx]):
        file_idx+=1

        print(f'Current filename_idx: {filename_idx}')
        
        with fs.open(filename, "rb") as azure_log_file:
            print(filename)
            with h5py.File(azure_log_file, "r") as log_file:

                state_data = log_file["state_data"]
                key_idx=0
                for key in list(state_data.keys()):
                    

                    current_state_data = state_data[key]
                    IQs.append(current_state_data[()].view(dtype=">i2").astype(dtype=float).view(dtype=complex))
                    timestamp = current_state_data.attrs["timestamp"]
                    _bscan_times.append([timestamp for idx in range(current_state_data.shape[0])])



    _bscan_times = np.array(_bscan_times)


    time_of_first_measurement = _bscan_times[0,0]
    time_of_last_measurement = _bscan_times[-1,-1] + 3*60 # Add three minutes to account for at least residual bscan


        
    bscan_times = _bscan_times - time_of_first_measurement

    bscan_data = [bscan_times, IQs]

    return bscan_data, time_of_first_measurement, time_of_last_measurement
    
def load_file(filename):
    

    # # example how to use this file below
    fs = connect_to_az_filesystem()

    IQs = []

    _bscan_times = []

        
    with fs.open(filename, "rb") as azure_log_file:
        print(filename)
        with h5py.File(azure_log_file, "r") as log_file:

            state_data = log_file["state_data"]
            key_idx=0
            for key in list(state_data.keys()):
                

                current_state_data = state_data[key]
                IQs.append(current_state_data[()].view(dtype=">i2").astype(dtype=float).view(dtype=complex))
                timestamp = current_state_data.attrs["timestamp"]
                _bscan_times.append([timestamp for idx in range(current_state_data.shape[0])])



    _bscan_times = np.array(_bscan_times)


    time_of_first_measurement = _bscan_times[0,0]
    time_of_last_measurement = _bscan_times[-1,-1] + 3*60 # Add three minutes to account for at least residual bscan


        
    bscan_times = _bscan_times - time_of_first_measurement

    bscan_data = [bscan_times, IQs]

    return bscan_data, time_of_first_measurement, time_of_last_measurement



def sort_files_by_timestamp(file_list):
    """
    Sorts a list of files based on the timestamp encoded in their names.

    Args:
        file_list (list of str): List of filenames with timestamps in the format `_YYYYMMDD_HHMMSS_fff.hdf5`.

    Returns:
        list of str: Sorted list of filenames from earliest to latest.
    """

    # Sort files using the extracted timestamp
    return sorted(file_list, key=extract_timestamp)

    
def load_iq_data(log_file, superloop, state, data_index):
    """Read out data from a given state and superloop and 'data_index', return a numpy array with data type complex.
    :param file: Path of the hdf5 log file, can be string or Pathlib.path-object.
    :param superloop: Integer index of the superloop to read out.
    :param state: Integer index of the state to read out.
    :param data_index: Index of the desired signal in the state's data matrix. If a timeslot, sensor id and signal type
        are known, this index can be determined using the information in the /meta/states group of the hdf5 file.
        See script below for more detailled comments.

    :return signal_complex: 2D numpy array with data type comples, containing the IQ signal.
        The first index counts the individual shots within the state.
        The second index is the time axis, the sampling frequency us 281250.0 Hz
        The absolute value is the signal's envelope, the complex phase is the signal's phase.
    """

    state_dataset = log_file[f"state_data/superloop_{superloop:05n}_state_{state:03n}"]
    signal_raw = state_dataset[data_index, :, :]

    signal_flat = signal_raw.view(dtype=">i2")
    signal_float = signal_flat.astype(dtype=float)
    signal_complex = signal_float.view(dtype=complex)

    return state_dataset.attrs["timestamp"], signal_complex




def read_out_log_file(log_file):
    """
    Read out the log file.
    The IQ data in the hdf5 file is stored in 3-dimensional matrices within the group 'state data'. For each state in
    each superloop, such a matrix exist and is stored as HDF5 Dataset with a name in the format
    'superloop_<nnnnn>_state_<mm>', where n and m are the zero-padded indices.
    The last (i.e. third) dimension of the matrix is the time axis. The middle (i.e. second) dimesnion of the matrix
    represent the state iterations. The first index defines the sensor that has picked up the signal, the timeslot in
    which the signal was recorded and the type of the signal (e. f. forward or backward signal).
    The mapping "first dimension integer index -> (sensor, timeslot, signal type) is stored for each state in the
    /meta/states group of the hdf5 file. To reverse this mapping, one can iterate through the mapping and create a
    nested dictionary.

    Args:
        log_file (_type_): _description_
    """

    # for each state that is contained in the file there is a groupin the /meta/states, so it is straight forward to
    # get a list of all states:
    state_keys = [
        key for key in log_file["meta/states"]
    ]  # this list contains strings 'state_<nnn>'

    # initialize lookup-dictionary. the keys on the top level are the integer state indices.
    index_mapping = {int(name[-3:]): dict() for name in state_keys}
    # in each of these groups, the mappings "index -> (timeslot, sensor, data type) is stored for the respective state.
    # Iterate through all states:
    for state in state_keys:
        # print(state)
        sensors_dataset = log_file["meta/states/" + state + "/active_sensors"]

        # Advanced HDF5 stuff: sensor_dataset is a 1-dimensional array of a compound data type. Each entry contains four
        # named fields. h5py turns this into a dictionary. The 'timeslot' and 'sensor_id' fields are integers.
        # The 'wf_dtype' field in an enum data type

        # extract the enum from the hdf5 file and turn it into a python IntEnum:
        sensor = sensors_dataset[0]
        wf_type = IntEnum("wf_type", h5py.check_enum_dtype(sensor.dtype[2]))

        # iterate through the whole mapping and populate the lookup-dictionary for this state:
        data_index = index_mapping[int(state[-3:])]
        for idx, sensor in enumerate(sensors_dataset):
            timeslot = sensor["timeslot"]
            sensor_id = sensor["sensor_id"]
            waveform_type = wf_type(
                sensor["wf_dtype"]
            ).name  # use the IntEnum's name (i.e. a string) as key

            # check if this timeslot is already represented, if not, create sub-dictionary for it:
            if timeslot not in data_index.keys():
                data_index.update({timeslot: dict()})

            # check if the sensor is already represented in the time slot dictionary, if not, create sub-dictionary:
            if sensor_id not in data_index[timeslot].keys():
                data_index[timeslot].update({sensor_id: dict()})

            # store the index for the waveform type:
            data_index[timeslot][sensor_id].update({waveform_type: idx})

    return index_mapping




def connect_to_az_filesystem() -> fsspec.AbstractFileSystem:
    """Connect to workspace and its default blobstorage and return
    a filesystem for the


    Returns:
        fsspec.AbstractFileSystem: Azure Filesystem
    """
    # workspace = Workspace.from_config(path=r"C:\Users\dheile\repos\rofm-hu-apps\daniel_test\config.json")
    workspace = Workspace.from_config()
    credential = DefaultAzureCredential()
    # credential = ManagedIdentityCredential()
    # workspace = Workspace.from_config()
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
    """Return files orderd by timestmp

    Args:
        fs (fsspec.AbstractFileSystem): Filesystem connected to Azure Blob Storage
        container_name (str): Name of container in Blobstorage
        sub_folder (str, optional): Eventual subfolder in container. Defaults to "".

    Returns:
        list: _description_
    """
    files = fs.glob(f"az://{container_name}/{prefix}/*.hdf5")
    return [f"az://{file}" for file in sort_files_by_timestamp(files)]


def get_iq_data_from_log_file(logfile: h5py.File,sensor: int,superloop: int,state: int,timeslot: int,direction="COMPLEX_IQ_FORWARD",):
    index_mapping = read_out_log_file(logfile)
    data_index = index_mapping[state][timeslot][sensor][direction]
    return load_iq_data(logfile, superloop, state, data_index)

def extract_timestamp(file_name, timestamp_pattern=re.compile(r"_(\d{8}_\d{6}_\d{3})\.hdf5$")):
    match = timestamp_pattern.search(file_name)
    if match:
        # Convert the timestamp to a datetime object for comparison
        timestamp_str = match.group(1)
        return datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S_%f")
    else:
        # If no match is found, consider it as a minimal date to sort it at the beginning
        return datetime.min
        
def get_possible_state_data_indices(h5file):
    state_data = h5file["state_data"]
    keys = state_data.keys()

    possible_states = set()
    possible_superloops = set()

    for key in list(keys):
        possible_superloops.add(int(key.split("_")[1]))
        possible_states.add(int(key.split("_")[-1]))

    return sorted(possible_superloops), sorted(possible_states)



def create_meta_data_dict() -> dict: 
    meta_data = {"file": "", "superloop": 0, "sensor": 0, "state": 0, "timeslot": 0,"direction": 0}
    return meta_data


def build_bscan_time_vector(meta_data_list):

    time_vector = []
    time_delta_superloop = 59.52 + 59.99 + 60.00 # time delta between superloops in s
    time_delta_timeslot = 0.00125 # time delta between timeslots in s

    for meta_data in meta_data_list:
        file = meta_data["file"]
        timestamp =  extract_timestamp(file).timestamp() #Unix timestamp
        superloop = meta_data["superloop"]
        state = meta_data["state"] # has to be considered for states unequal 0
        timeslot = meta_data["timeslot"]
        
        if state == 0:
            time_delta_state = 0
        if state == 1:
            time_delta_state = 59.52
        if state == 2:
            time_delta_state = 59.52 + 59.99

        absolute_time = timestamp + superloop*time_delta_superloop + time_delta_state 
        time_vector.append(absolute_time)

    return time_vector



def get_full_data_from_log_file(fs, file):
    """Iterate through the log file and print out the structure
 
    Args:
        log_file (h5py.File): Log file to be printed out.
    """
    
    IQs = [None]*55*10
    timestamps = [None]*55*10
    index = 0

    with fs.open(file, "rb") as file_name:

        with h5py.File(file_name, "r") as log_file:

            state_data = log_file["state_data"]
            
            for key in list(state_data.keys()):
                
                current_state_data = state_data[key]
                IQs[index:index+current_state_data.shape[0]] = current_state_data[()]
                timestamp = current_state_data.attrs["timestamp"]
                timestamps[index:index+current_state_data.shape[0]] = [timestamp for idx in range(current_state_data.shape[0])]

                index += current_state_data.shape[0]

    return timestamps, IQs



def get_bscan_from_log_file(
    logfile: h5py.File,
    sensor: int,
    superloop: int,
    state: int,
    timeslot: int,
    direction="COMPLEX_IQ_FORWARD",
):
    """Get B-Scan data from gvien log file
 
    Args:
        logfile (h5py.File): log file to be read out.
        sensor (int): ID of the sensor.
        superloop (int): Superloop number.
        state (int): state number
        timeslot (int): timeslot number.
        direction (str, optional): String giving the detection direction.
                                   Defaults to 'COMPLEX_IQ_FORWARD'.
 
    Returns:
        _type_: Bscan from the log file for the given parameters.
    """
    index_mapping = read_out_log_file(logfile)
    data_index = index_mapping[state][timeslot][sensor][direction]
    return load_iq_data(logfile, superloop, state, data_index)
 

