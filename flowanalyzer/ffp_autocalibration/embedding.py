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
import torchvision
from torchvision import transforms
import pickle
from scipy.stats import pearsonr


def norm_from_zero_to_one(array: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """
    Rescale the input array between min_val and max_val
    
    array (np.ndarray): input array to be rescaled
    min_val (float): floor value of rescaled array
    max_val (float): ceiling value of rescaled array

    return: rescaled array (np.ndarray)
    """

    return (array - min_val) / (max_val - min_val)


def segment_integration(X_time: np.ndarray, X_vals_embedded: np.ndarray, y_time: np.ndarray) -> np.ndarray:
    """
    Integrate the embedding sectionwise
    
    X_time (np.ndarray): input timestamps
    X_vals_embedded (np.ndarray): input values
    y_time (list): target timestamps

    return: X_vals_embedded_integrated (np.ndarray)
    """

    X_vals_embedded_integrated = np.empty((y_time.shape[0], X_vals_embedded.shape[1]))
 
    for separator_measurement_idx in range(y_time.shape[0]):
        
        min_time = 0.0 if separator_measurement_idx == 0 else y_time[separator_measurement_idx-1]
        max_time = y_time[separator_measurement_idx]
     
        condition = (X_time>=min_time) & (X_time<max_time)
        
        current_X_time, current_X_vals_embedded = X_time[condition], X_vals_embedded[condition]
        X_vals_embedded_integrated[separator_measurement_idx] = np.trapz(current_X_vals_embedded, current_X_time, axis=0)

    return X_vals_embedded_integrated

def embed(X_time: np.ndarray, X_vals: np.ndarray, y_time: list, y_vals: list, configuration: list, sensor_coupling: float, min_val: float, max_val: float) -> np.ndarray:
        """
        Preprocess the X and y data
        
        X_time (np.ndarray): input timestamps
        X_vals (np.ndarray): input values
        y_time (list): target timestamps
        y_vals (list): target values
        sensor_coupling (float): coupling factor of sensor
        min_val (float): normalization range (min)
        max_val (float): normalization range(max)

        return: _X_vals (np.ndarray)
        """
        
        # Set manual seed (optional)
        torch.manual_seed(100) 

        # Define the device: "cuda" if GPU is available, else "cpu"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 

        # Initialize pretrained ResNet model in evaluation mode
        resnet = torchvision.models.resnet50(weights='DEFAULT').to(device)
        resnet.eval() # Freeze weights

        # Initialize normalization for ResNet model
        preprocess = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        # Number of values to embed
        num_of_vals = len(X_vals)

        # Calculate embedding vector
        X_vals_embedded = np.empty((num_of_vals, resnet.fc.out_features + 1)) # Add one to last dimension to account for configuration_idx
        
        for val_idx in range(num_of_vals):
                
            current_X_vals = np.copy(X_vals[val_idx])

            # Initialize X_vals_input array
            X_vals_input = np.empty((1, 3, current_X_vals.shape[0], current_X_vals.shape[1]-10)) # -10 to cut out the first 10 values due to noise

            # Normalize data to sensor coupling, i.e., coupling factor
            current_X_vals *= sensor_coupling

            # Subtract mean value, i.e., DC-block
            current_X_vals -= np.mean(current_X_vals, axis=0)

            # Normalize to small range around 0 to 1
            X_vals_input[0,0,:,:] = norm_from_zero_to_one(np.abs(current_X_vals[:,10:]), min_val=0, max_val=max_val) # Store absolute value in dim=0
            X_vals_input[0,1,:,:] = norm_from_zero_to_one(np.real(current_X_vals[:,10:]), min_val=min_val, max_val=max_val) # Store real part in dim=1
            X_vals_input[0,2,:,:] = norm_from_zero_to_one(np.imag(current_X_vals[:,10:]), min_val=min_val, max_val=max_val) # Store imaginary part in dim=2

            with torch.no_grad():

                processed_batch = preprocess(torch.tensor(X_vals_input, dtype=torch.float, device=device)) 
                
                X_vals_embedded[val_idx, :-1] = resnet(processed_batch).cpu().numpy()
                X_vals_embedded[val_idx, -1] = float(configuration[val_idx])#%55

            #print(f'Embedding progess --- Batch {str(val_idx+1).zfill(int(np.ceil(np.log10(num_of_vals))))}/{num_of_vals}', end="\r")

        return X_vals_embedded


def reduce_embedding_dims(X_time: np.ndarray, X_vals_embedded: np.ndarray, y_time: np.ndarray, y_vals: np.ndarray, configuration: list, dims_to_keep: int) -> np.ndarray:
    """
    Reduce the embedding vector by finding maximum correlations in all dimensions of embedding.
    
    X_time (np.ndarray): input timestamps
    X_vals (np.ndarray): input values
    y_time (np.ndarray): target timestamps
    y_vals (np.ndarray): target values
    dims_to_keep (int): number of embedding dimensions to keep

    return: X_vals_embedded_reduced (np.ndarray)
    """

    initial_dims = X_vals_embedded.shape[1] - 1 # Subtract last entry which indicates the configuration

    X_vals_embedded_reduced = np.empty((X_vals_embedded.shape[0], dims_to_keep+1)) # Add 1 for last index

    for configuration_idx in range(55): # Loop over all possible configurations
        #print(f'Current configuration: {configuration_idx}')
        current_X_time = X_time[np.array(configuration)==configuration_idx]
        current_X_vals_embedded = X_vals_embedded[np.array(configuration)==configuration_idx, :-1] # Do not include last entry in integration

        X_vals_embedded_integrated = segment_integration(current_X_time, current_X_vals_embedded, y_time) 

        correlation = np.empty(initial_dims)

        for dim_idx in range(initial_dims):
            
            statistic, pvalue = pearsonr(X_vals_embedded_integrated[:,dim_idx], y_vals)
            correlation[dim_idx] = statistic

        ffp_indices = np.argsort(np.abs(correlation))
 
        #sign = correlation[ffp_indices[-dims_to_keep:]]/np.abs(correlation[ffp_indices[-dims_to_keep:]])

        X_vals_embedded_reduced[np.array(configuration)==configuration_idx,:-1] = X_vals_embedded[np.array(configuration)==configuration_idx,:][:,ffp_indices[-dims_to_keep:]]# * sign
        X_vals_embedded_reduced[np.array(configuration)==configuration_idx,-1] = X_vals_embedded[np.array(configuration)==configuration_idx,-1] # Keep last entry
 
    return X_vals_embedded_reduced


def embed_continuum(X_vals: np.ndarray, configuration: int, sensor_coupling: float, min_val: float, max_val: float, resnet, preprocess, device) -> np.ndarray:
        """
        Preprocess the X and y data
        
        X_time (np.ndarray): input timestamps
        X_vals (np.ndarray): input values
        y_time (list): target timestamps
        y_vals (list): target values
        sensor_coupling (float): coupling factor of sensor
        min_val (float): normalization range (min)
        max_val (float): normalization range(max)

        return: _X_vals (np.ndarray)
        """
        
        # Number of values to embed
        num_of_vals = len(X_vals)

        # Calculate embedding vector
        X_vals_embedded = np.empty((1, resnet.fc.out_features + 1)) # Add one to last dimension to account for configuration_idx
        
        # Initialize X_vals_input array
        X_vals_input = np.empty((1, 3, 224, 113-10)) # -10 to cut out the first 10 values due to noise

        # Normalize data to sensor coupling, i.e., coupling factor
        X_vals *= sensor_coupling

        # Subtract mean value, i.e., DC-block
        current_X_vals -= np.mean(X_vals, axis=0)

        # Normalize to small range around 0 to 1
        X_vals_input[0,0,:,:] = norm_from_zero_to_one(np.abs(X_vals[:,10:]), min_val=0, max_val=max_val) # Store absolute value in dim=0
        X_vals_input[0,1,:,:] = norm_from_zero_to_one(np.real(X_vals[:,10:]), min_val=min_val, max_val=max_val) # Store real part in dim=1
        X_vals_input[0,2,:,:] = norm_from_zero_to_one(np.imag(X_vals[:,10:]), min_val=min_val, max_val=max_val) # Store imaginary part in dim=2

        with torch.no_grad():

            processed_batch = preprocess(torch.tensor(X_vals_input, dtype=torch.float, device=device)) 
            
            X_vals_embedded[0, :-1] = resnet(processed_batch).cpu().numpy()
            X_vals_embedded[0, -1] = float(configuration)#%55

        #print(f'Embedding progess --- Batch {str(val_idx+1).zfill(int(np.ceil(np.log10(num_of_vals))))}/{num_of_vals}', end="\r")

        return X_vals_embedded
