"""
filling level provides a class to estimate the liquid level in a pipe.
It was designed based on the data from gas-lift wells in North Dakota (Continental)
It assumes annular or stratified wavy flow conditions

Author(s): Phillip Stockel
"""


from collections import deque
import numpy as np

# import matplotlib.pyplot as plt


def normalize(x: np.ndarray, maxx: float, minx: float) -> np.ndarray:
    """
    normalization function (can be replaced by general function from repo in the future)
    """
    y = (x - minx) / (maxx - minx)
    y[y > 1] = 1
    y[y < 0] = 0
    return y


def movmean_batch(x: np.ndarray, k: int) -> np.ndarray:
    """
    calculated moving mean on batch of data
    x (np.ndarray): input data
    k (int): window size
    """
    k2 = int(np.ceil((k - 1) / 2))
    x1 = x
    x1 = np.insert(x1, 0, np.ones(k2) * np.mean(x[: k2 + 1]))
    k2 = int(np.floor((k - 1) / 2))
    x1 = np.insert(x1, len(x1), np.ones(k2) * np.mean(x[-(k2 + 1) :]))

    return np.convolve(x1, np.ones(k) / k, mode="valid")


class fillingLevel:
    """
    fillingLevel is used to estimate the liquid level in a pipe.
    It was designed based on the data from gas-lift wells in North Dakota (Continental)
    It assumes annular or stratified wavy flow conditions

    init (method): inits class using paramteres of measurement configuration
    estimate (method): estimates liquid level based on batch of bscans
    reset (method): resets all buffer and variables

    process_direct (method):    processes direct signal magnitudes for
                                batch of bscans and calculates filling level
    process_transm (method):    processes direct signal magnitudes from transmission
                                measurements and calculates filling level
    check_flow_condition (method):  checks if annular or stratified wavy flow condition
                                    is present
    movmean_buffer (method):    moving average based on buffered values and timestamps
    set_minmax(method):         calculates minimum and maximum levels for normalization

    """

    def __init__(self, params:dict):
        """
        inits filling_level object

        fs_ascan (float):   sampling frequency of ascans
        fs_bscan (float):   sampling frequency of bscans
        n_ascans (int):     number of ascans per bscan
        """

        self.ACTIVATION_THRESHOLD = 300
        self.ANNULARFLOW_THRESHOLD = 150

        self.store_normalized = params['store_normalized']
        self.fs_ascan = params['fs_ascan']
        self.fs_bscan =  params['fs_bscan']
        self.n_ascans =  params['n_ascans']

        # attributes for direct signal processing
        self.direct_minimum_min2max = self.ACTIVATION_THRESHOLD
        self.direct_minlevel = None
        self.direct_maxlevel = None
        self.direct_meanlevel = None
        self.direct_max2min = None
        self.direct_noise = None
        self.direct_signal_idx = None

        # attributes for trasnmission signal processing
        self.transm_minimum_min2max = self.ACTIVATION_THRESHOLD
        self.transm_minlevel = None
        self.transm_maxlevel = None
        self.transm_meanlevel = None
        self.transm_max2min = None
        self.transm_signal_idx = None

        # duration used for estimation of moving mean
        self.T_flowcond = 60 * 15
        self.T_mm = 60 * 30
        self.flowcond_buffer_len = int(self.T_flowcond* self.fs_bscan)
        self.mm_buffer_len = int(self.T_mm * self.fs_bscan)
        self.direct_minimum_min2max

        # circular buffers for storing the values used for calculating the moving average
        self.topsensor_mean_buffer = deque([], maxlen=self.flowcond_buffer_len)
        self.direct_mean_buffer = deque([], maxlen=self.mm_buffer_len)
        self.transm_mean_buffer = deque([], maxlen=self.mm_buffer_len)
        self.direct_timestamp_buffer = deque([], maxlen=self.mm_buffer_len)
        self.transm_timestamp_buffer = deque([], maxlen=self.mm_buffer_len)

        filling_angles = np.array([30, 60, 90, 135, 180]) * np.pi / 180
        self.filling_percent = (
            1 / (2 * np.pi) * (2 * filling_angles - np.sin(2 * filling_angles))
        ).reshape((-1, 1))

        self.ema_timestamp = None
        self.ema_lam = 0.01
        self.filling_level_ema = None

        self.flow_condition = None
        self.highest_evaluable_sensor = None

        self.direct_normalized_buffer = []
        self.transm_normalized_buffer = []

    def reset(self):
        """
        Resets all buffer and variables
        Called if stored data is no longer connected to current data
        (e.g. manifold connected to other well)
        """

        self.direct_minimum_min2max = self.ACTIVATION_THRESHOLD
        self.direct_minlevel = None
        self.direct_maxlevel = None
        self.direct_meanlevel = None
        self.direct_max2min = None
        self.direct_noise = None
        self.direct_signal_idx = None

        self.transm_minimum_min2max = self.ACTIVATION_THRESHOLD
        self.transm_minlevel = None
        self.transm_maxlevel = None
        self.transm_meanlevel = None
        self.transm_max2min = None
        self.transm_signal_idx = None

        self.topsensor_mean_buffer = deque([], maxlen=self.flowcond_buffer_len)
        self.direct_mean_buffer = deque([], maxlen=self.mm_buffer_len)
        self.transm_mean_buffer = deque([], maxlen=self.mm_buffer_len)
        self.direct_timestamp_buffer = deque([], maxlen=self.mm_buffer_len)
        self.transm_timestamp_buffer = deque([], maxlen=self.mm_buffer_len)

        self.ema_timestamp = None
        self.filling_level_ema = None
        self.flow_condition = None
        self.highest_evaluable_sensor = None

        self.direct_normalized_buffer = []

    def estimate(self, direct: np.ndarray, transm: np.ndarray, timestamps):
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
        filling level (np.ndarray)
        filling level_mm (np.ndarray): filling level smoothed with exponential moving average
        """

        # --- Process direct signals ------------------------#
        if isinstance(direct, np.ndarray):
            # extract direct signal magnitude from bscans
            direct_mag = self.__extract_magnitude(direct, self.direct_signal_idx)

            # process direct signal magnitudes
            filling_level_direct = self.__process_direct(direct_mag, timestamps)

        else:
            filling_level_direct = None

        # --- Process transmission signals ------------------------#

        if isinstance(transm, np.ndarray):
            # extract direct signal magnitude from transmission bscans
            transm_mag = self.__extract_magnitude(direct, self.direct_signal_idx)

            # process direct signal magnitudes from transmission measurements
            filling_level_transm = self.__process_transm(
                transm_mag, timestamps, direct_mag, filling_level_direct
            )

        else:
            filling_level_transm = None

        # --------------- postprocess filling level ----------------------#

        filling_level, filling_level_ema_batch = self.__postprocess_filling_level(
            filling_level_direct, filling_level_transm, timestamps
        )

        if self.flow_condition == "stratified_wavy":
            stratified_flow = np.ones(filling_level.shape)
        else:
            stratified_flow = np.zeros(filling_level.shape)

        return filling_level, filling_level_ema_batch, stratified_flow


    def get_normalized(self):
        """
        Returns normalized direct and transmission signal magnitudes
        """
        if self.store_normalized and self.direct_maxlevel is not None:
            direct = np.concatenate(self.direct_normalized_buffer,axis=1)
        else:
            direct = None
        if self.store_normalized and self.transm_maxlevel is not None:
            transm = np.concatenate(self.transm_normalized_buffer,axis=1)
        else:
            transm = None
        return direct, transm
    



    def __postprocess_filling_level(
        self,
        filling_level_direct: np.ndarray,
        filling_level_transm: np.ndarray,
        timestamps: np.ndarray,
    ) -> np.ndarray:
        """
        Postprocess filling level estimation

        filling_level_direct (np.ndarray): filling level from direct signal estimation
        filling_level_transm (np.ndarray): filling level from transmission signal estimation
        """
        # check which data was used
        if not isinstance(filling_level_direct, np.ndarray):
            filling_level = filling_level_transm
        elif not isinstance(filling_level_transm, np.ndarray):
            filling_level = filling_level_direct
        else:
            filling_level = (filling_level_direct + filling_level_transm) / 2

        # use exponential movoing average to smooth filling level estimation
        filling_level_ema_batch = filling_level.copy()
        if self.filling_level_ema is None:
            self.filling_level_ema = filling_level[0]
        else:
            # update exponential moving average depending on how long no data was received
            oneminlam = (1 - self.ema_lam) ** (
                timestamps[0] - self.ema_timestamp
            ) * self.fs_bscan
            self.filling_level_ema = self.filling_level_ema * oneminlam + filling_level[
                0
            ] * (1 - oneminlam)
            filling_level_ema_batch[0] = self.filling_level_ema
        for i in range(1, len(filling_level)):
            self.filling_level_ema = (
                self.filling_level_ema * (1 - self.ema_lam)
                + filling_level[i] * self.ema_lam
            )
            filling_level_ema_batch[i] = self.filling_level_ema
        self.ema_timestamp = timestamps[-1]

        return filling_level, filling_level_ema_batch



    def __extract_magnitude(self, bscan: np.ndarray, ascan_idx) -> np.ndarray:
        """
        Extracts magnitude from bscan

        bscan (np.ndarray): input bscan
        ascan_idx (int):    index of maximum magnitude in ascan (direc signal)
        """
        # inputs is full bscan
        if bscan.ndim == 4:
            if ascan_idx is None:
                mean_val = np.mean(np.mean(abs(bscan), axis=2), axis=0)
                self.direct_signal_idx = np.argmax(mean_val, axis=1)

            mag = np.array(
                [bscan[:, i, :, ascan_idx[i]] for i in range(bscan.shape[1])]
            )
        # bscan is already containing only direct signal magnitude
        else:
            mag = abs(bscan)
        return mag




    def __process_direct(self, direct_mag, timestamps) -> np.ndarray:
        """
        Process direct signal magnitudes for batch of bscans and calculates filling level

        direct (np.ndarray):    direct signal magnitues
                                dimensions 1.: sensor index, 2.: bscan index, 3.: ascan index
        timestamps (np.ndarray):timestamps of bscans

        return:
        filling level_direct (np.ndarray)
        """
        direct_mag_mean = np.mean(abs(direct_mag), axis=2, keepdims=True)

        if direct_mag.shape[1] >= self.mm_buffer_len:
            # calculate moving mean
            direct_mag_mm = np.array(
                [
                    movmean_batch(
                        direct_mag_mean[i, :, 0], int(self.T_mm * self.fs_bscan)
                    )
                    for i in range(direct_mag.shape[0])
                ]
            ).reshape((direct_mag.shape[0], direct_mag_mean.shape[1], 1))
            mm_direct = np.tile(direct_mag_mm, (1, 1, self.n_ascans))

            # buffer mean_val
            for i in range(self.mm_buffer_len):
                self.direct_mean_buffer.append(
                    direct_mag_mean[:, i - self.mm_buffer_len, 0]
                )
                self.direct_timestamp_buffer.append(timestamps[i - self.mm_buffer_len])
        else:
            # buffer mean_val
            for i in range(len(timestamps)):
                self.direct_mean_buffer.append(direct_mag_mean[:, i, 0])
                self.direct_timestamp_buffer.append(timestamps[i])

            # calculate moving mean for timestamp using buffered values
            mm_direct = np.zeros(direct_mag_mean.shape)
            for i in range(len(timestamps)):
                mm_direct[:, i, 0] = self.__movmean_buffer(
                    timestamps[i], self.direct_timestamp_buffer, self.direct_mean_buffer
                )

        # remove slowly varying bias (moving mean) from direct signal magnitudes
        direct_mag_0mm = (direct_mag - mm_direct).reshape((direct_mag.shape[0], -1))

        # calculate noise level in direct signal
        self.__estimate_noise_level(direct_mag,timestamps)

        # set minimum distance between min and max level
        self.direct_minimum_min2max = np.maximum(
            np.mean(self.direct_noise[:2]) * 2, self.ACTIVATION_THRESHOLD
        )

        # calculate min and max level
        self.direct_minlevel, self.direct_maxlevel = self.__set_minmax(
            direct_mag_0mm,
            self.direct_minlevel,
            self.direct_maxlevel,
            self.direct_minimum_min2max,
        )

        # check flow condition
        self.__check_flow_condition(direct_mag)

        # normalize direct signal magnitudes using min and max level
        direct_normalized = normalize(
            -direct_mag_0mm, -self.direct_minlevel, -self.direct_maxlevel
        )
        direct_normalized[self.highest_evaluable_sensor :, :] = 0

        # buffer normalized direct signal magnitudes for debugging
        if self.store_normalized:
            self.direct_normalized_buffer.append(direct_normalized)

        # check at which sensor lqiuid is present
        filling_level_activation = direct_normalized > 0.5

        # calculate filling level
        filling_level_direct = np.max(
            filling_level_activation * self.filling_percent, axis=0
        )

        return filling_level_direct


    def __estimate_noise_level(self, direct_mag:np.ndarray,timestamps:np.ndarray)->np.ndarray:
        """
        Estimates noise level in direct signal magnitudes
        """

        # x = np.arange(direct_mag.shape[2])
        # skip = 10
        # cur_direct_noise =np.zeros((direct_mag.shape[0],direct_mag.shape[1]))
        # for j in range(direct_mag.shape[0]):
        #     for i in range(direct_mag.shape[1]):
        #         z = np.polyfit(x[::skip],direct_mag[j,i,::skip], 2)
        #         p = np.poly1d(z)
        #         direct_mag_0mm = direct_mag[j,i,:]- p(x)
        #         cur_direct_noise[j,i] = np.max(direct_mag_0mm)-np.min(direct_mag_0mm)
        #         # cur_direct_noise[j,i] = np.std(direct_mag_0mm)
        # cur_direct_noise = np.mean(cur_direct_noise,axis=1)

        cur_direct_noise = np.mean(np.max(direct_mag, axis=2) - np.min(direct_mag, axis=2), axis=1)
   
        if self.direct_noise is None:
            self.direct_noise = cur_direct_noise
        else:
            # update exponential moving average depending on how long no data was received
            oneminlam = (1 - self.ema_lam) ** (
                timestamps[int(len(timestamps) / 2)] - self.ema_timestamp
            ) * self.fs_bscan
            self.direct_noise = self.direct_noise * oneminlam + cur_direct_noise * (
                1 - oneminlam
            )



    def __process_transm(
        self, transm_mag, timestamps, direct_mag, filling_level_direct
    ) -> np.ndarray:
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
        transm_mag_mean = np.mean(abs(transm_mag), axis=2, keepdims=True)

        if transm_mag.shape[1] >= self.mm_buffer_len:
            # calculate moving average for batch of tranbsmission signal magnitudes
            transm_mag_mm = np.array(
                [
                    movmean_batch(
                        transm_mag_mean[i, :, 0], int(self.T_mm * self.fs_bscan)
                    )
                    for i in range(transm_mag.shape[0])
                ]
            ).reshape((transm_mag.shape[0], transm_mag_mean.shape[1], 1))
            mm_transm = np.tile(transm_mag_mm, (1, 1, self.n_ascans))

            # buffer mean_val
            for i in range(self.mm_buffer_len):
                self.transm_mean_buffer.append(
                    transm_mag_mean[:, i - self.mm_buffer_len, 0]
                )
                self.transm_timestamp_buffer.append(timestamps[i - self.mm_buffer_len])
        else:
            # buffer mean_val

            for i in range(len(timestamps)):
                self.transm_mean_buffer.append(transm_mag_mean[:, i, 0])
                self.transm_timestamp_buffer.append(timestamps[i])

            # calculate moving average for transmission signal magnitudes
            mm_transm = np.zeros(transm_mag_mean.shape)
            # get moving mean for timestamp
            for i in range(len(timestamps)):
                mm_transm[:, i, 0] = self.__movmean_buffer(
                    timestamps[i], self.transm_timestamp_buffer, self.transm_mean_buffer
                )
        # remove moving mean from transmission signbal magnitudes
        transm_mag_0mm = (transm_mag - mm_transm).reshape((transm_mag.shape[0], -1))

        # set minimum distance between min and max level
        if isinstance(direct_mag, np.ndarray):
            self.transm_minimum_min2max = (
                self.direct_minimum_min2max
                / np.std(direct_mag[0, :])
                * np.std(transm_mag[0, :])
            )
        else:
            self.transm_minimum_min2max = self.ACTIVATION_THRESHOLD

        # calculate min and max level
        self.transm_minlevel, self.transm_maxlevel = self.__set_minmax(
            transm_mag_0mm,
            self.transm_minlevel,
            self.transm_maxlevel,
            self.transm_minimum_min2max,
        )

        # normalise transmission signal magnitudes
        transm_normalized = normalize(
            -transm_mag_0mm, -self.transm_minlevel, -self.transm_maxlevel
        )

        # buffer normalized transmission signal magnitudes for debugging
        if self.store_normalized:
            self.transm_normalized_buffer.append(transm_normalized)

        # get maximum and minimum filling levels from direct signal estimation
        idx = np.argmax(transm_normalized[0, :])
        max_level = filling_level_direct[idx]
        idx = np.argmin(transm_normalized[0, :])
        min_level = filling_level_direct[idx]

        # calculate filling level
        filling_level_transm = (
            transm_normalized[0, :] * (max_level - min_level) + min_level
        )

        return filling_level_transm



    def __check_flow_condition(self,mag:np.ndarray):
        """
        Checks if annular or stratified wavy flow condition is present
        """
        for i in range(mag.shape[1]):
            self.topsensor_mean_buffer.append(np.mean(mag[4, i, :]) )
        max2min = np.max(np.array(self.topsensor_mean_buffer))-np.min(np.array(self.topsensor_mean_buffer))

        # depending on flow condition not all sensors can be used for filling level estimation
        if max2min > self.ANNULARFLOW_THRESHOLD and max2min > self.direct_noise[4] * 2:
            self.flow_condition = "annular"
            self.highest_evaluable_sensor = 2
        else:
            self.flow_condition = "stratified_wavy"
            self.highest_evaluable_sensor = 5




    def __set_minmax(self, mag: np.ndarray, minlevel, maxlevel, minimum_min2max):
        """
        Calculates the minimum and maximum level based on input magnitudes and old values

        mag (np.ndarray): input magnitudes
        minlevel (float): current minimum level
        minlevel (float): current maximum level
        minimum_min2max (float): minimum distance between minimum and maximum

        return:
        minlevel (float): updated minimum level
        minlevel (float): updated maximum level
        """

        # defines at which percentile of ordered statistic the maximum/minimum level is defined
        sorted = np.sort(mag, axis=1)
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
        percentile_min = 0.01 * np.ones(med.shape)

        # extract minumum and maximum from ordered statistic (to ignore outliers)
        cur_min_vals = np.array(
            [
                sorted[i, int(percentile_min[i] * mag.shape[1])]
                for i in range(mag.shape[0])
            ]
        ).reshape((mag.shape[0], -1))
        cur_max_vals = np.array(
            [
                sorted[i, int(percentile_max[i] * mag.shape[1])]
                for i in range(mag.shape[0])
            ]
        ).reshape((mag.shape[0], -1))
        cur_min2max = cur_max_vals - cur_min_vals

        if np.any(minlevel) is None:
            minlevel = cur_min_vals
            maxlevel = minlevel + minimum_min2max
            for i in range(len(cur_min_vals)):
                if i < 2:
                    if cur_min2max[i] > minimum_min2max:
                        maxlevel[i] = cur_max_vals[i]
                else:
                    if cur_min2max[i] > minimum_min2max:
                        maxlevel[i] = cur_max_vals[i]
                        minlevel[i] = cur_min_vals[i]
                    else:
                        maxlevel[i] = cur_max_vals[i]
                        minlevel[i] = cur_max_vals[i] - minimum_min2max

        else:
            update_idx = cur_max_vals > maxlevel * 1.1

            maxlevel[update_idx] = cur_max_vals[update_idx]
            update_idx = cur_min_vals < minlevel * 1.1
            minlevel[update_idx] = cur_min_vals[update_idx]

            update_idx = (cur_min_vals - minlevel) / (maxlevel - minlevel) < 0.1
            minlevel[update_idx] = (
                minlevel[update_idx] * (1 - 0.05) + cur_min_vals[update_idx] * 0.05
            )

            update_idx = (cur_min_vals - minlevel) / (maxlevel - minlevel) < 0.1
            minlevel[update_idx] = (
                minlevel[update_idx] * (1 - 0.05) + cur_min_vals[update_idx] * 0.05
            )

        return minlevel, maxlevel




    def __movmean_buffer(self, timestamp, timestamp_buffer, level_buffer):
        """
        Calculates moving average based on buffered values and
        timestamps for the input timestamp

        timestamp (float): input timestamp
        timestamp_buffer (np.ndarray): buffered timestamps
        level_buffer (np.ndarray): buffered levels

        return:
        mm (float): moving average for input timestamp
        """
        timestamps = np.array(timestamp_buffer)
        levels = np.array(level_buffer)
        conf = np.minimum(1, (self.T_mm / 2) / (1e-3 + abs(timestamp - timestamps)))
        mm = np.average(levels, weights=conf, axis=0)
        return mm
