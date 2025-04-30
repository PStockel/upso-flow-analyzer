"""
filling level provides a class to estimate the liquid level in a pipe.
It was designed based on the data from gas-lift wells in North Dakota (Continental)
It assumes annular or stratified wavy flow conditions

"""

# Constants
MINIMUM_MINMAX = 300
ACTIVATION_THRESHOLD = 0.5
ANNULARFLOW_THRESHOLD = 150
ONLY_DIRECT = True
BUFFER_NORMALIZED = False

T_MM = 60 * 30
T_FLOWCOND = 60 * 15

from collections import deque
import numpy as np

# import matplotlib.pyplot as plt


def minmax_normalize(x: np.ndarray, maxx: float, minx: float) -> np.ndarray:
    """
    normalization function (can be replaced by general function from repo in the future)

    Args:
        x (np.ndarray): input data
        maxx (float): maximum value
        minx (float): minimum value

    Returns:
        y (np.ndarray): normalized data
    """
    y = (x - minx) / (maxx - minx)
    y[y > 1] = 1
    y[y < 0] = 0
    return y


def movmean_batch(x: np.ndarray, window_len: int) -> np.ndarray:
    """
    calculated moving mean on batch of data

    Args:
        x (np.ndarray): input data
        window_len (int): window length

    Returns:
       (np.ndarray): moving mean
    """
    pad_len = int(np.ceil((window_len - 1) / 2))
    x_padded = x
    x_padded = np.insert(x_padded, 0, np.ones(pad_len) * np.mean(x[: pad_len + 1]))
    pad_len = int(np.floor((window_len - 1) / 2))
    x_padded = np.insert(
        x_padded, len(x_padded), np.ones(pad_len) * np.mean(x[-(pad_len + 1) :])
    )

    x_mm = np.convolve(x_padded, np.ones(window_len) / window_len, mode="valid")

    return x_mm


class FillingLevel:
    """
    FillingLevel describes the current liquid level in the pipe.
    """

    filling_angles = np.array([30, 60, 90, 135, 180]) * np.pi / 180
    filling_percent = (
        1 / (2 * np.pi) * (2 * filling_angles - np.sin(2 * filling_angles))
    ).reshape((-1, 1))

    def __init__(self, direct_normalized: np.ndarray, transm_normalized: np.ndarray):
        # --------------- postprocess filling level ----------------------#

        # check at which sensor liiuid is present
        direct_activation = direct_normalized > ACTIVATION_THRESHOLD

        if direct_normalized is not None:
            # calculate filling level
            self.level_direct = np.max(direct_activation * self.filling_percent, axis=0)

        if transm_normalized is not None:
            if direct_normalized is not None:
                # get maximum and minimum filling levels from direct signal estimation
                idx = np.argmax(transm_normalized[0, :])
                max_level = self.level_direct[idx]
                idx = np.argmin(transm_normalized[0, :])
                min_level = self.level_direct[idx]
            else:
                max_level = self.filling_percent[1]
                min_level = 0

            # calculate filling level
            self.level_transm = (
                transm_normalized[0, :] * (max_level - min_level) + min_level
            )

        # check which data was used
        if not isinstance(self.level_direct, np.ndarray):
            self.level = self.level_transm
        elif ONLY_DIRECT or not isinstance(self.level_transm, np.ndarray):
            self.level = self.level_direct
        else:
            self.level = (self.level_direct + self.level_transm) / 2

        self.level_ema = None


class SignalHandler:
    """
    SignalHandler is used to process the bscans and extract the direct signal magnitudes.
    It can be used for direct signal measurements as well as for transmission measurements.
    """

    def __init__(self, params: dict):
        """
        inits SignalHandler object
        """
        self.params = params

        self.ascan_idx = None

        self.minimum_min2max = ACTIVATION_THRESHOLD
        self.minlevel = None
        self.maxlevel = None
        self.meanlevel = None
        self.max2min = None
        self.noise_level = None

        self.ema_lam = 0.01
        self.ema_timestamp = None

        self.mm_buffer_len = int(T_MM * self.params["fs_bscan"])
        self.mean_buffer = deque([], maxlen=self.mm_buffer_len)  # circular buffer
        self.timestamp_buffer = deque([], maxlen=self.mm_buffer_len)  # circular buffer

    def handle(self, bscans: np.ndarray, timestamps: np.ndarray):
        """
        Handles bscans and extracts magnitude
        """
        self.timestamps = timestamps
        self.bscans = bscans
        self.__extract_magnitude()

    def remove_mm(self) -> np.ndarray:
        self.mag_0mm = (self.mag - self.mag_mm).reshape((self.mag.shape[0], -1))

    def moving_average(self) -> np.ndarray:
        """
        Calculates moving average
        """
        mag_mean = np.mean(abs(self.mag), axis=2, keepdims=True)

        if self.mag.shape[1] >= self.mm_buffer_len:
            mag_mean_mm = np.array(
                [
                    movmean_batch(mag_mean[i, :, 0], self.mm_buffer_len)
                    for i in range(self.mag.shape[0])
                ]
            ).reshape((self.mag.shape[0], mag_mean.shape[1], 1))

            self.mag_mm = np.tile(mag_mean_mm, (1, 1, self.params["n_ascans"]))

            # buffer mean_val
            for i in range(self.mm_buffer_len):
                self.mean_buffer.append(mag_mean[:, i - self.mm_buffer_len, 0])
                self.timestamp_buffer.append(self.timestamps[i - self.mm_buffer_len])
        else:
            # buffer mean_val
            for i in range(len(self.timestamps)):
                self.mean_buffer.append(mag_mean[:, i, 0])
                self.timestamp_buffer.append(self.timestamps[i])

            # calculate moving mean for timestamp using buffered values
            self.mag_mm = np.zeros(mag_mean.shape)
            for i in range(len(self.timestamps)):
                self.mag_mm[:, i, 0] = self.__movmean_buffer(self.timestamps[i])

    def estimate_noise_level(self):
        """
        Estimates noise level in direct signal magnitudes
        """

        cur_noise = np.median(
            np.max(self.mag, axis=2) - np.min(self.mag, axis=2), axis=1
        )

        if self.noise_level is None:
            self.noise_level = cur_noise
        else:
            # update exponential moving average depending on how long no data was received
            oneminlam = (1 - self.ema_lam) ** (
                self.timestamps[int(len(self.timestamps) / 2)] - self.ema_timestamp
            ) * self.params["fs_bscan"]
            self.noise_level = self.noise_level * oneminlam + cur_noise * (
                1 - oneminlam
            )
        self.ema_timestamp = self.timestamps[-1]

    def set_minmax(self):
        """
        Calculates the minimum and maximum level based on stored magnitudes past min and max levels
        """

        # defines at which percentile of ordered statistic the maximum/minimum level is defined
        sorted = np.sort(self.mag_0mm.copy(), axis=1)
        med = sorted[:, int(sorted.shape[1] / 2)]

        # adjust percentiles based on median
        # percentile =0.2
        # percentile_max =1+percentile*(abs(sorted[:,-1]-med)/(sorted[:,-1]-sorted[:,0])-1)
        # percentile_min =percentile*(1-abs(sorted[:,0]-med)/(sorted[:,-1]-sorted[:,0]))

        # adjust upper percentile based on median
        percentile_max = 0.2
        percentile_max = 1 + percentile_max * (
            abs(sorted[:, -1] - med) / (sorted[:, -1] - sorted[:, 0]) - 1
        )
        percentile_min = 0.01 * np.ones(med.shape[0])

        # extract minumum and maximum from ordered statistic (to ignore outliers)
        cur_min_vals = np.array(
            [
                sorted[i, int(percentile_min[i] * self.mag_0mm.shape[1])]
                for i in range(self.mag_0mm.shape[0])
            ]
        ).reshape((self.mag_0mm.shape[0], -1))
        cur_max_vals = np.array(
            [
                sorted[i, int(percentile_max[i] * self.mag_0mm.shape[1])]
                for i in range(self.mag_0mm.shape[0])
            ]
        ).reshape((self.mag_0mm.shape[0], -1))
        cur_min2max = cur_max_vals - cur_min_vals

        if np.any(self.minlevel) is None:
            self.minlevel = cur_min_vals
            self.maxlevel = self.minlevel + self.minimum_min2max
            for sensor_idx in range(len(cur_min_vals)):
                if sensor_idx < 2:
                    if cur_min2max[sensor_idx] > self.minimum_min2max:
                        self.maxlevel[sensor_idx] = cur_max_vals[sensor_idx]
                else:
                    if cur_min2max[sensor_idx] > self.minimum_min2max:
                        self.maxlevel[sensor_idx] = cur_max_vals[sensor_idx]
                        self.minlevel[sensor_idx] = cur_min_vals[sensor_idx]
                    else:
                        self.maxlevel[sensor_idx] = cur_max_vals[sensor_idx]
                        self.minlevel[sensor_idx] = (
                            cur_max_vals[sensor_idx] - self.minimum_min2max
                        )

        else:
            update_idx = cur_max_vals > self.maxlevel * 1.1

            self.maxlevel[update_idx] = cur_max_vals[update_idx]
            update_idx = cur_min_vals < self.minlevel * 1.1
            self.minlevel[update_idx] = cur_min_vals[update_idx]

            update_idx = (cur_min_vals - self.minlevel) / (
                self.maxlevel - self.minlevel
            ) < 0.1
            self.minlevel[update_idx] = (
                self.minlevel[update_idx] * (1 - 0.05) + cur_min_vals[update_idx] * 0.05
            )

            update_idx = (cur_min_vals - self.minlevel) / (
                self.maxlevel - self.minlevel
            ) < 0.1
            self.minlevel[update_idx] = (
                self.minlevel[update_idx] * (1 - 0.05) + cur_min_vals[update_idx] * 0.05
            )

    def __extract_magnitude(self) -> np.ndarray:
        """
        Extracts magnitude from bscan
        """
        # inputs is full bscan
        if self.bscans.ndim == 4:
            if self.ascan_idx is None:
                mean_val = np.mean(np.mean(abs(self.bscans), axis=2), axis=0)
                self.ascan_idx = np.argmax(mean_val, axis=1)

            self.mag = np.array(
                [
                    abs(self.bscans[:, i, :, self.ascan_idx[i]])
                    for i in range(self.bscans.shape[1])
                ]
            )
        # bscan is already containing only direct signal magnitude
        else:
            self.mag = abs(self.bscans)

    def __movmean_buffer(self, timestamp: float) -> float:
        """
        Calculates moving average based on buffered values and
        timestamps for the input timestamp

        timestamp (float): input timestamp
        timestamp_buffer (np.ndarray): buffered timestamps
        level_buffer (np.ndarray): buffered levels

        return:
        mm (float): moving average for input timestamp
        """
        timestamps = np.array(self.timestamp_buffer)
        levels = np.array(self.mean_buffer)
        conf = np.minimum(1, (T_MM / 2) / (1e-3 + abs(timestamp - timestamps)))
        mm = np.average(levels, weights=conf, axis=0)
        return mm


class FillingLevelEstimator:
    """
    FillingLevelEstimator is used to estimate the liquid level in a pipe.
    It was designed based on the data from gas-lift wells in North Dakota (Continental)
    It assumes annular or stratified wavy flow conditions

    init (method): inits class using paramteres of measurement configuration
    estimate (method): estimates liquid level based on batch of bscans
    get_normalized (method): returns normalized direct and transmission signal magnitudes

    __process_direct (method):    processes direct signal magnitudes for
                                batch of bscans and calculates filling level
    __process_transm (method):    processes direct signal magnitudes from transmission
                                measurements and calculates filling level
    __check_flow_condition (method):  checks if annular or stratified wavy flow condition
                                    is present


    """

    def __init__(self, params: dict):
        """
        inits filling_level_estimator object

        """

        self.params = params

        self.direct_signal_handler = SignalHandler(params)
        self.transm_signal_handler = SignalHandler(params)

        # exponential moving average parameters and variables
        self.ema_timestamp = None
        self.ema_lam = 0.01
        self.filling_level_ema = None

        self.flow_condition = None
        self.highest_evaluable_sensor = None
        self.flowcond_buffer_len = int(T_FLOWCOND * self.params["fs_bscan"])
        self.topsensor_mean_buffer = deque([], maxlen=self.flowcond_buffer_len)

        self.direct_normalized_buffer = []
        self.transm_normalized_buffer = []

    def estimate(
        self, direct_data: np.ndarray, transm_data: np.ndarray, timestamps: np.ndarray
    ):
        """
        Estimates the filling level using a batch of bscans as input

        direct (np.ndarray):    input bscans with direct signal measurements
                (full bscans or direct signal magnitues)
                dimensions: 1.: bscan index, 2.: sensor index, 3.: ascan index, 4.: ascans
                or 1.: sensor index, 2.: bscan index, 3.: ascan index
        transm (np.ndarray):    input bscans with trasnmission signal measurements
                (full bscans or direct signal magnitues)
                dimensions: 1.: bscan index, 2.: sensor index, 3.: ascan index, 4.: ascans
                or 1.: sensor index, 2.: bscan index, 3.: ascan index
        timestamp (float):      timestamp of bscan

        return:
        filling level (FillingLevel): estimated filling level
        startified_flow (np.ndarray): flag displaying if flow is stratified
        """

        if isinstance(direct_data, np.ndarray):
            self.direct_signal_handler.handle(direct_data, timestamps)
            direct_normalized = self.__process_direct()
        else:
            direct_normalized = None

        if isinstance(transm_data, np.ndarray):
            self.transm_signal_handler.handle(transm_data, timestamps)
            transm_normalized = self.__process_transm()

        else:
            transm_normalized = None

        self.__check_flow_condition()

        # for annular flow only the lower 2 sensors are used
        direct_normalized[self.highest_evaluable_sensor :, :] = 0

        # calculate Filling Level based on normalized magnitudes
        filling_level = FillingLevel(direct_normalized, transm_normalized)

        filling_level = self.__postprocess_filling_level(filling_level, timestamps)

        if self.flow_condition == "stratified_wavy":
            stratified_flow = np.ones(filling_level.level.shape)
        else:
            stratified_flow = np.zeros(filling_level.level.shape)

        return filling_level, stratified_flow

    def get_direct_mag(self):
        """
        Returns direct signal magnitude
        """
        if self.direct_signal_handler.ascan_idx is not None:
            return self.direct_signal_handler.mag
        else:
            return None

    def get_transm_mag(self):
        """
        Returns direct signal magnitude
        """
        if self.transm_signal_handler.ascan_idx is not None:
            return self.transm_signal_handler.mag
        else:
            return None

    def get_normalized(self):
        """
        Returns normalized direct and transmission signal magnitudes
        """
        if BUFFER_NORMALIZED and self.direct_signal_handler.maxlevel is not None:
            direct = np.concatenate(self.direct_normalized_buffer, axis=1)
        else:
            direct = None
        if BUFFER_NORMALIZED and self.transm_signal_handler.maxlevel is not None:
            transm = np.concatenate(self.transm_normalized_buffer, axis=1)
        else:
            transm = None
        return direct, transm

    def __postprocess_filling_level(
        self, filling_level: FillingLevel, timestamps: np.ndarray
    ) -> FillingLevel:
        """
        Postprocess filling level estimation

        Args:
        filling_level (FillingLevel): estimated filling level estimation

        return:
        filling_level_ema (FillingLevel): postprocessed filling level estimation
        """

        # use exponential moving average to smooth filling level estimation
        filling_level_ema_batch = filling_level.level.copy()

        if self.filling_level_ema is None:
            self.filling_level_ema = filling_level.level[0]
        else:
            # update exponential moving average depending on how long no data was received
            oneminlam = (1 - self.ema_lam) ** (
                timestamps[0] - self.ema_timestamp
            ) * self.params["fs_bscan"]
            self.filling_level_ema = (
                self.filling_level_ema * oneminlam
                + filling_level.level[0] * (1 - oneminlam)
            )
            filling_level_ema_batch[0] = self.filling_level_ema
        for ascan_idx, level in enumerate(filling_level.level):
            self.filling_level_ema = (
                self.filling_level_ema * (1 - self.ema_lam) + level * self.ema_lam
            )
            filling_level_ema_batch[ascan_idx] = self.filling_level_ema
        self.ema_timestamp = timestamps[-1]

        filling_level.level_ema = filling_level_ema_batch

        return filling_level

    def __process_direct(self) -> np.ndarray:
        """
        Process direct signal magnitudes for batch of bscans and calculates filling level

        direct (np.ndarray):    direct signal magnitues
                                dimensions 1.: sensor index, 2.: bscan index, 3.: ascan index
        timestamps (np.ndarray):timestamps of bscans

        return:
        filling level_direct (np.ndarray)
        """

        self.direct_signal_handler.moving_average()

        # remove slowly varying bias (moving mean) from direct signal magnitudes
        self.direct_signal_handler.remove_mm()

        # calculate noise level in direct signal magnitudes
        self.direct_signal_handler.estimate_noise_level()

        # adjust minimum distance between min and max level
        self.direct_signal_handler.minimum_min2max = np.maximum(
            np.mean(self.direct_signal_handler.noise_level[:2]) * 2, MINIMUM_MINMAX
        )

        # calculate min and max level
        self.direct_signal_handler.set_minmax()

        # normalize direct signal magnitudes using min and max level
        direct_normalized = minmax_normalize(
            -self.direct_signal_handler.mag_0mm,
            -self.direct_signal_handler.minlevel,
            -self.direct_signal_handler.maxlevel,
        )

        # buffer normalized direct signal magnitudes for debugging
        if BUFFER_NORMALIZED:
            self.direct_normalized_buffer.append(direct_normalized)

        return direct_normalized

    def __process_transm(self) -> np.ndarray:
        """
        Process direct signal magnitudes from trasnmission measurements and calculates filling level

        transm_mag (np.ndarray):    direct signal magnitues from trasnmission measurements
                                    dimensions 1.: sensor index, 2.: bscan index, 3.: ascan index
        timestamps (np.ndarray):    timestamps of bscans
        direct_mag (np.ndarray):    direct signal magnitudes
        filling_level_direct (np.ndarray): filling level from direct signal estimation

        return:
        filling level_transm (np.ndarray)
        """

        self.transm_signal_handler.moving_average()

        # remove slowly varying bias (moving mean) from direct signal magnitudes
        self.transm_signal_handler.remove_mm()

        # adjust minimum distance between min and max level
        self.direct_signal_handler.minimum_min2max = np.maximum(
            np.mean(self.direct_signal_handler.noise_level[:2]) * 2, MINIMUM_MINMAX
        )

        # set minimum distance between min and max level
        if isinstance(self.direct_signal_handler.bscans, np.ndarray):
            self.transm_signal_handler.minimum_min2max = (
                self.direct_signal_handler.minimum_min2max
                / np.std(self.direct_signal_handler.mag[0, :])
                * np.std(self.transm_signal_handler.mag[0, :])
            )
        else:
            self.transm_signal_handler.minimum_min2max = MINIMUM_MINMAX

        # calculate min and max level
        self.transm_signal_handler.set_minmax()

        # normalise transmission signal magnitudes
        transm_normalized = minmax_normalize(
            -self.transm_signal_handler.mag_0mm,
            -self.transm_signal_handler.minlevel,
            -self.transm_signal_handler.maxlevel,
        )

        # buffer normalized transmission signal magnitudes for debugging
        if BUFFER_NORMALIZED:
            self.transm_normalized_buffer.append(transm_normalized)

        return transm_normalized

    def __check_flow_condition(self):
        """
        Checks if annular or stratified wavy flow condition is present
        """

        for i in range(self.direct_signal_handler.mag.shape[1]):
            self.topsensor_mean_buffer.append(
                np.mean(self.direct_signal_handler.mag[4, i, :])
            )
        max2min = np.max(np.array(self.topsensor_mean_buffer)) - np.min(
            np.array(self.topsensor_mean_buffer)
        )

        # print(f"max2min: {max2min}, Direct Noise: {self.direct_signal_handler.noise_level[4]}")

        # depending on flow condition not all sensors can be used for filling level estimation
        if (
            max2min > ANNULARFLOW_THRESHOLD
            and max2min > 0.5 * self.direct_signal_handler.noise_level[4]
        ):
            self.flow_condition = "annular"
            self.highest_evaluable_sensor = 2
        else:
            self.flow_condition = "stratified_wavy"
            self.highest_evaluable_sensor = 5

        # Idea: threshold based on min2max in sensor at 6:00
