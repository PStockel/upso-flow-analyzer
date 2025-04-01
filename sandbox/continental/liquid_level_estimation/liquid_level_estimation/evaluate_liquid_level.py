# -*- coding: utf-8 -*-
"""
Created on Tue Mar 25 11:13:55 2025

@author: pstockel
"""


from filling_level import FillingLevelEstimator
import h5py
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import argparse
import utils
import logging


# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

class PathManager:
    """
    Handles the setup and validation of paths.
    """

    def __init__(self, input_data: str, output_data: str, sensor: str):
        self.input_data = input_data
        self.output_data = output_data
        self.sensor = sensor
        self._sensor_path = None
        self._output_path = None

    def set_sensor_path(self) -> None:
        """
        Set and validate the sensor path.
        """
        sensor_path = os.path.join(self.input_data, self.sensor)
        if not os.path.exists(sensor_path):
            raise FileNotFoundError(f"Sensor data not found at {sensor_path}")
        self._sensor_path = sensor_path
        logging.info(f"Sensor path set to: {self._sensor_path}")

    def set_output_path(self) -> None:
        """
        Set and create the output path.
        """
        output_path = os.path.join(self.output_data, self.sensor)
        os.makedirs(output_path, exist_ok=True)
        self._output_path = output_path
        logging.info(f"Output path set to: {self._output_path}")

    @property
    def sensor_path(self) -> str:
        return self._sensor_path

    @property
    def output_path(self) -> str:
        return self._output_path
    

class DataEvalutator:

    def __init__(self,sensor_path: str,output_path:str):

        self.sensor_path = sensor_path
        self.output_path = output_path
        self._sensor_files = []

        self.params = {'fs_ascan':43.42790356725589, 'fs_bscan':1/60.05355510567174, 'n_ascan':2608}
        self.filling_level_estimator = FillingLevelEstimator(self.params)

    def collect_sensor_data(self, file_extension: str = "*.hdf5") -> None:
        """
        Collect sensor data files with the specified extension.
        """
        sensor_files = glob.glob(
            os.path.join(self.sensor_path, "**", file_extension),
            recursive=True
        )
        if not sensor_files:
            logging.warning(
                f"No sensor files found in {self.sensor_path}"
                + f"with extension {file_extension}"
            )
        self._sensor_files = sensor_files
        logging.info(f"Collected {len(sensor_files)} sensor files.")


    def evaluate_files(self):

        
        for file in self._sensor_files:

            self.evaluate_file(file)

    def evaluate_file(self,input_file):
        
        bscan_data_raw, time_of_first_measurement, time_of_last_measurement = utils.load_file(input_file)
        X_time, X_vals = bscan_data_raw[0], bscan_data_raw[1]

        X_direct = np.array(X_vals)[:,25:34:2,:,:]
        X_trans = np.array(X_vals)[:,35:40:2,:,:]




        self.timestamps = (X_time[:,0].reshape((-1,1))+
                           time_of_first_measurement+
                           (np.arange(self.params['n_ascan'])/self.params['fs_ascan']).reshape((1,-1))).reshape((-1))


        filling,stratified_flow_flag = self.filling_level_estimator.estimate(X_direct,X_trans,X_time[:,0])

        self.filling_perc =filling.level
        self.stratified_flow = stratified_flow_flag
        self.direct_mag = self.filling_level_estimator.get_direct_mag().reshape((X_direct.shape[1],-1))
        self.transm_mag = self.filling_level_estimator.get_transm_mag().reshape((X_trans.shape[1],-1))

        logging.info(f"Evaluated file: {input_file}")

        self.write_hdf5(input_file)

    def write_hdf5(self,input_file_path):


        file_name = input_file_path.split('\\')[-1].split('/')[-1].split('.')[0]
        file = h5py.File(self.output_path+'/'+file_name+'_filling_level.hdf5', "w")
        file.create_dataset(
                    "timestamps",
                    shape=self.timestamps.shape,
                    data = self.timestamps,
                    dtype=np.float32,
                )
        file.create_dataset(
                    "direct_mag",
                    shape=self.direct_mag.shape,
                    data = self.direct_mag,
                    dtype=np.float32,
                )
        file.create_dataset(
                    "transm_mag",
                    shape=self.transm_mag.shape,
                    data = self.transm_mag,
                    dtype=np.float32,
                )
        file.create_dataset(
                    "perc_filling_level",
                    shape=self.filling_perc.shape,
                    data = self.filling_perc,
                    dtype=np.float32,
                )
        file.create_dataset(
                    "stratified_flow",
                    shape=self.stratified_flow.shape,
                    data = self.stratified_flow,
                    dtype=np.int8,
                )
        
        file.close()

        logging.info(f"File written to {self.output_path}/{file_name}_filling_level.hdf5")

def parse_arguments() -> argparse.Namespace:
    """
    Initializes and parses command-line arguments.
    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Run the evaluation of the short config measurements"
    )
    parser.add_argument(
        "--input-data",
        type=str,
        required=True,
        help="The path to the input data"
    )
    parser.add_argument(
        "--output-data",
        type=str,
        required=True,
        help="Output path for the evaluation results",
    )
    parser.add_argument(
        "--sensor", type=str, required=True, help="The sensor to evaluate"
    )
    return parser.parse_args()
    
def main():

    logging.info('started')
    args = parse_arguments()
    path_manager = PathManager(args.input_data, args.output_data, args.sensor)

    logging.info('path manager finished')
    path_manager.set_sensor_path()
    path_manager.set_output_path()
    data_evalution = DataEvalutator(path_manager.sensor_path,path_manager.output_path)

    data_evalution.collect_sensor_data()
    data_evalution.evaluate_files()
    
 

if __name__ == "__main__":
    main()