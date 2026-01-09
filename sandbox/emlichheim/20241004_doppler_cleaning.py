import datetime as dt
from pathlib import Path
import pandas as pd

import matplotlib.pyplot as plt
import numpy as np
from common.waveform import WaveformDataType
from config import MpfConfigType
from common.ids import MpfSensorId
from config.measurement import MpfMeasurementCfg
from common.data_types.state_data import StateDataKey
from datalogging_v2.hdf5_multi_file_record import Hdf5MultiFileDataRecordReader

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter
from scipy.signal import lfilter

import os

from sandbox.emlichheim.decompression import Decompression

# from emlichheim_data.raw_signals import time_stamps

B02_SAMPLING_FREQUENCY = 125000.0
C01_SAMPLING_FREQUENCY = 281250.0

MAKE_PLOTS = True


def reconstruct_0_90_Degree(IQ_FWD_Complex, IQ_BWD_Complex):
    I_RE_0 = (IQ_FWD_Complex.real + IQ_BWD_Complex.real) / 2
    Q_IM_0 = (IQ_FWD_Complex.imag - IQ_BWD_Complex.imag) / 2

    I_RE_90 = (IQ_FWD_Complex.imag + IQ_BWD_Complex.imag) / 2
    Q_IM_90 = (-IQ_FWD_Complex.real + IQ_BWD_Complex.real) / 2

    IQ_0_Complex = I_RE_0 + 1.0j * Q_IM_0
    IQ_90_Complex = I_RE_90 + 1.0j * Q_IM_90

    return IQ_0_Complex, IQ_90_Complex


def reconstruct_fwd_bwd(IQ_0_Complex, IQ_90_Complex):
    IQ_FWD_RE = IQ_0_Complex.real - IQ_90_Complex.imag
    IQ_FWD_IM = IQ_0_Complex.imag + IQ_90_Complex.real

    IQ_BWD_RE = IQ_0_Complex.real + IQ_90_Complex.imag
    IQ_BWD_IM = -IQ_0_Complex.imag + IQ_90_Complex.real

    IQ_FWD_Complex = IQ_FWD_RE + 1.0j * IQ_FWD_IM
    IQ_BWD_Complex = IQ_BWD_RE + 1.0j * IQ_BWD_IM

    return IQ_FWD_Complex, IQ_BWD_Complex


def calc_circular_segment_area(h: float, r: float) -> float:
    area = (r**2) * np.arccos(1 - h / r) - (r - h) * (np.sqrt(2 * r * h - h**2))
    return area


def calc_circular_segment_fraction(h: float, r: float = 0.5) -> float:
    area_circle = np.pi * r**2
    area_circle_segment = (r**2) * np.arccos(1 - h / r) - (r - h) * (np.sqrt(2 * r * h - h**2))
    return area_circle_segment / area_circle


def read_doppler(path: Path):
    with Hdf5MultiFileDataRecordReader.reader(
        str(path), allow_unsafe_config_reads=True
    ) as data_log:
        measurement_cfg: MpfMeasurementCfg
        measurement_cfg = data_log.config[MpfConfigType.MpfMeasurement]

        nco_frequency_idx = (
            measurement_cfg.state_list[1].timeslot_list[0].sensor_timeslots[0].rx.nco_frequency_id
        )
        nco_frequency_key = "NcoFrequency{0:d}".format(nco_frequency_idx)
        nco_frequency = measurement_cfg.iq_demodulation_params[nco_frequency_key]

        # read pattern sequence from sensor 01, because in Emlicheim, mux-boards A and B are swapped:
        tx_sequence_index = (
            measurement_cfg.state_list[0].timeslot_list[0].sensor_timeslots[0].tx.mux_pattern_id
        )
        tx_sequence = (
            measurement_cfg.sensor_setups[0]
            .mux_pattern_list[tx_sequence_index]
            .mux_active_pin_id_list
        )
        print(tx_sequence)

        print("tx_sequence")
        print(len(tx_sequence))

        # this data contains the doppler signals:
        key_00_fwd = StateDataKey(0, MpfSensorId.SENSOR_A, WaveformDataType.COMPLEX_IQ_FORWARD)
        key_00_bwd = StateDataKey(0, MpfSensorId.SENSOR_A, WaveformDataType.COMPLEX_IQ_BACKWARD)

        # this data is recorded at the opposite side of the pipe and hopefully does not contain doppler data:
        key_01_fwd = StateDataKey(0, MpfSensorId.SENSOR_B, WaveformDataType.COMPLEX_IQ_FORWARD)
        key_01_bwd = StateDataKey(0, MpfSensorId.SENSOR_B, WaveformDataType.COMPLEX_IQ_BACKWARD)

        doppler_out_fwd = list()  # will collect the signals, one list entr for each superloop:
        doppler_out_bwd = list()  # will collect the signals, one list entr for each superloop:

        iq_doppler_fwd = np.empty((0, 85), dtype=np.complex128)
        iq_doppler_bwd = np.empty((0, 85), dtype=np.complex128)
        iq_noise_fwd = np.empty((0, 85), dtype=np.complex128)
        iq_noise_bwd = np.empty((0, 85), dtype=np.complex128)
        time_stamps = np.empty((0))

        if len(tx_sequence) == 1:
            for state_data in data_log.iter_state_data():
                iq_doppler_fwd = np.append(iq_doppler_fwd, state_data.get_data(key_00_fwd), axis=0)
                iq_doppler_bwd = np.append(iq_doppler_bwd, state_data.get_data(key_00_bwd), axis=0)
                iq_noise_fwd = np.append(iq_noise_fwd, state_data.get_data(key_01_fwd), axis=0)
                iq_noise_bwd = np.append(iq_noise_bwd, state_data.get_data(key_01_bwd), axis=0)
                time_stamps = np.append(time_stamps, state_data.get_timestamps(), axis=0)

                print(iq_doppler_fwd.shape)
        elif len(tx_sequence) == 8:
            for state_data in data_log.iter_state_data():
                if state_data.super_loop_iter == 0:
                    iq_doppler_fwd = np.append(
                        iq_doppler_fwd, state_data.get_data(key_00_fwd), axis=0
                    )
                    iq_doppler_bwd = np.append(
                        iq_doppler_bwd, state_data.get_data(key_00_bwd), axis=0
                    )
                    iq_noise_fwd = np.append(iq_noise_fwd, state_data.get_data(key_01_fwd), axis=0)
                    iq_noise_bwd = np.append(iq_noise_bwd, state_data.get_data(key_01_bwd), axis=0)
                    time_stamps = np.append(time_stamps, state_data.get_timestamps(), axis=0)

        print("returned shape")
        print(iq_doppler_fwd.shape)
        doppler_out_fwd = (iq_doppler_fwd, iq_noise_fwd)
        doppler_out_bwd = (iq_doppler_bwd, iq_noise_bwd)
    return doppler_out_fwd, doppler_out_bwd, nco_frequency, time_stamps


def plot_hf_b_scans(b_scan, f_det, dc_block=True, plot_title="", vmax=15):
    # type hints to get auto-completion in pychharm
    ax_bscan: Axes
    ax_ref: Axes
    fig: Figure

    decompression = Decompression(f_sig=f_det, sig_shape=b_scan.shape)

    if dc_block:
        b_scan = b_scan - np.mean(b_scan, axis=0)

    b_scan_high = decompression.decompress_iq(b_scan, "fwd")

    # ref_reader.CalculateGasFlow_HighResolution()
    # start_time = dt.datetime.fromtimestamp(time_stamps[0]).astimezone(timezone('Europe/Berlin'))
    # end_time = dt.datetime.fromtimestamp(time_stamps[-1]).astimezone(timezone('Europe/Berlin'))
    #
    # print(start_time, end_time)
    # ref_flow = ref_reader.GetHighResolutionDataByTime('GasFlow (m3ph)', start_time, end_time)

    # fig, (ax_bscan, ax_ref) = plt.subplots(nrows=2, ncols=1)
    # fig, ax_dict = plt.subplot_mosaic([['bscan', 'colorbar'], ['refplot', 'colorbar']], width_ratios=[0.9, 0.1])
    if MAKE_PLOTS:
        fig, ax_dict = plt.subplot_mosaic(
            [
                ["bscan", "colorbar"],
            ],
            width_ratios=[0.9, 0.1],
        )

    ax_bscan = ax_dict["bscan"]
    extent = (
        0,
        b_scan_high.shape[0],
        b_scan_high.shape[1] // (decompression.f_s_upsampled // decompression.f_s),
        0,
    )
    pic = ax_bscan.imshow(
        np.transpose(b_scan_high),
        aspect="auto",
        extent=extent,
        vmin=-vmax,
        vmax=vmax,
        interpolation="none",
        cmap="jet",
    )
    fig.suptitle("Amplitude " + plot_title)
    ax_bscan.set_xlabel("shot index")
    ax_bscan.yaxis.set_major_formatter(EngFormatter())
    # ax_bscan.set_ylabel("A-Scan time [s]")
    ax_bscan.set_ylabel("A-Scan time [raw IQ samples]")
    fig.colorbar(pic, cax=ax_dict["colorbar"])
    # ax_ref.plot(ref_flow)
    # ax_ref.set_xlim((start_time, end_time))
    # ax_ref.set_xlabel("Local Time (US Central)")
    # ax_ref.set_ylabel("Reference gas flow [m3/h]")
    # ax_ref.grid(True)
    fig.tight_layout()

    spec = np.fft.fft2(b_scan_high)
    spec = np.fft.fftshift(spec)
    freq_ax = np.fft.fftfreq(b_scan_high.shape[1], 1.0 / decompression.f_s_upsampled)
    freq_ax = np.fft.fftshift(freq_ax)
    # A refelction's signal's shift in cycles between two shots:
    shift_ax = np.fft.fftfreq(b_scan_high.shape[0], 1.0)
    shift_ax = shift_ax / decompression.f_lo  # scale from cycles to seconds
    shift_ax = np.fft.fftshift(shift_ax)
    extent = (shift_ax[0], shift_ax[-1], freq_ax[-1], freq_ax[0])
    if MAKE_PLOTS:
        plt.figure()

        plt.imshow(np.transpose(np.abs(spec)), aspect="auto", vmax=500000, extent=extent)
        plt.xlabel("reflection's shift per shot [s]")
        plt.ylabel("Frequency in A-Scan [Hz]")
        plt.xlim((-8e-7, 2e-7))
        plt.ylim(-140e3, -280e3)
        plt.colorbar()
        plt.title(plot_title)
        plt.tight_layout()


def analyze_speed(cleaned_iq, label=""):
    doppler_prf = 1.0 / 1.24e-3
    v_ph = 2651.0

    doppler_shift = np.sum(cleaned_iq[0:-1, :] * np.conj(cleaned_iq[1::, :]), axis=1)
    time = np.arange(len(doppler_shift)) / doppler_prf  # relative time axis for doppler shifts

    if MAKE_PLOTS:
        plt.figure("histogram")
        plt.title("Doppler amplitude histogram sensor " + str(sensor_index))
        plt.xlabel("Amplitude")
        plt.ylabel("Frequency")
        plt.hist(np.abs(doppler_shift), 500, label=label)
        plt.grid(True)
        plt.legend()

    n = 500
    b = np.ones(n) / n
    a = 1.0

    doppler_shift_avr = lfilter(b, a, doppler_shift)
    tau_avr = np.angle(doppler_shift_avr, deg=False) / (2.0 * np.pi * nco_frequency)
    v_tau_avr = v_ph * tau_avr * doppler_prf / 2

    selection = np.abs(doppler_shift_avr) > 0.0

    print(str(np.mean(v_tau_avr[selection])) + "m/s")

    r = ((88.9 - 2 * 8) / 2) / 1000

    # heights calculation for EM361 with filling level fraction 50% = 0,5
    h = ((88.9 - 2 * 8) / 1000) * 0.5

    # Heights calculation for EM71 with alhpa=90 or alpha=135 Degree
    h = r * (1 - np.cos((90 / 180 * np.pi) / 2))
    # print(h)

    # Calculate the cross section area of the water phase
    Area = calc_circular_segment_area(h, r)

    print(str(Area) + "m2")

    # calculate the volume flow cross section * flowspeed and convert to hours
    Flow = Area * np.mean(v_tau_avr[selection]) * 60 * 60

    # print volume flow
    print(str(Flow) + "m3/h")

    # print volume flow for 24h
    print(str(Flow * 24) + "m3/24h")

    fig = plt.figure("velocity")
    if MAKE_PLOTS:
        plt.title("doppler velocity sensor " + str(sensor_index))
        plt.scatter(
            time[selection],
            v_tau_avr[selection],
            c=np.abs(doppler_shift_avr[selection]),
            vmin=200,
            vmax=6000,
            alpha=0.5,
            s=2,
            label=label,
        )
        plt.colorbar()
        # plt.plot(time, v_tau_avr, '.', label=label, markersize=2)
        plt.legend()
        ax1 = plt.gca()
        ax1.set_xlabel("Time [s]")
        ax1.set_ylabel(r"$v_{doppler}$ [m/s]")
        ax1.set_ylim([-0.25, 1.0])
        # ax1.set_ylim([-3,5.5])
        ax1.grid(True)
        plt.show()

    return fig, v_tau_avr[selection], time[selection], doppler_shift_avr[selection]


def calc_volume_flow(
    v_avg, Filling_level_fraction, pipe_diameter_mm=88.9, wall_thickness_mm=8, log=False
):
    r = ((pipe_diameter_mm - 2 * wall_thickness_mm) / 2) / 1000

    # h = r * (1 - np.cos((90 / 180 * np.pi) / 2))
    h = ((pipe_diameter_mm - 2 * wall_thickness_mm) / 1000) * Filling_level_fraction

    # Calculate the cross section area of the water phase
    Area = calc_circular_segment_area(h, r)

    # calculate the volume flow cross section * flowspeed and convert to hours
    Volume_Flow = Area * v_avg * 60 * 60

    if log:
        print("Filling_level_fraction:" + str(Filling_level_fraction))
        print("v_avg:" + str(v_avg) + "m/s")
        print("r:" + str(r) + "m")
        print("h:" + str(h) + "m")
        print("A:" + str(Area) + "m2")
        print("volume Flow" + str(Volume_Flow) + "m3/h")

    return Volume_Flow


# PTN12 EM71
noise_measurement_path = Path(
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_round_noise_20250929_081835_777.hdf5"
)
# noise_measurement_path = Path(r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_104425_439.hdf5")

# PTN12 EM71
File_List = [
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_084528_207.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_085323_950.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_090119_837.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_090915_712.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_091711_401.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_092507_333.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_093303_056.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_094058_896.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_094854_775.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_095650_487.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_100446_380.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_101242_232.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_102037_984.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_102833_841.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_103629_590.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_104425_439.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_105221_252.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_110017_091.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_110812_974.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_111608_691.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_112404_581.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_113200_454.hdf5",
    r"\\lohfile1\Groups\FlowMeter-FieldtestData\2024\02_Emlichheim_HarbourEnergy\20250929_Doppler_PTN12_EM71\EM71_doppler_20250929_113956_189.hdf5",
]


noise_measurement_fwd, noise_measurement_bwd, nco_frequency, time_stamps_noise = read_doppler(
    noise_measurement_path
)

sensor_index = 4
noise_sensor_index = 8
print("analyzing data with active TX sensor: ", sensor_index)

# for the ideas behind the following math, see documents in
# "\\linfile1\Groups\ProcessControl_FlowMeter\I-0515-01890_MPF_Product_Platform_Development\Work\60_Physics\10_Know-How"

# first of all, apply a cd-block. This will be used anyway, to my understanding should be possible to place anywhere in
# the evaluation (beacuse it is all linear), so use it as early as possible to have nice spectra:

# data from the 'noise only' sensor:

noise_sensor_fwd_iq = noise_measurement_fwd[1] - np.mean(noise_measurement_fwd[1], axis=0)


# this sensor will later pick up doppler signals (here noise only, too, because tx was deativated):
doppler_sensor_fwd_iq = noise_measurement_fwd[0] - np.mean(noise_measurement_fwd[0], axis=0)


# calculate spectra. Here, arrays of 1D-FFTs alon the time axis are calculated, in contrast to 2D-FFTs that will be used later for the
# doppler evaluation:

n_fft = 2048  # use TTF longer that iq_signals for nicer plotting
# n_fft = noise_sensor_iq.shape[-1]  # use FFT length that matches the orignal signal length
noise_sensor_spectra = np.fft.fft(noise_sensor_fwd_iq, n_fft, axis=-1)

doppler_sensor_spectra = np.fft.fft(doppler_sensor_fwd_iq, n_fft, axis=-1)

# frequency axis for plotting:
freq_ax = np.fft.fftfreq(n_fft, 1.0 / C01_SAMPLING_FREQUENCY)

# a 'transfer function' is needed to calculate the noise in the doppler-sensor data from the noise in the noise-sensor
# data. The transfer function will adjust phase and amplitude in the FFT-Space and conpensates differences in the
# hardware channels and differences in the coulpling of the same EMI source into the differnt sensors.

# calculate the tarnsfer function (still not scaled by amplitude) for each shot and average over all shots:
transfer_function = np.mean(doppler_sensor_spectra * np.conj(noise_sensor_spectra), axis=0)


# calculate the average noise sensor's power spectrum for scaling:
noise_sensor_power = np.mean(noise_sensor_spectra * np.conj(noise_sensor_spectra), axis=0)

# scale the transfer function:
transfer_function = transfer_function / noise_sensor_power

print("Test")

if MAKE_PLOTS:
    fig3 = plt.figure()
    plt.title("Nosie transfer function sensor " + str(sensor_index))
    plt.plot(
        np.fft.fftshift(freq_ax), np.abs(np.fft.fftshift(transfer_function)), label="amplitude"
    )
    plt.plot(np.fft.fftshift(freq_ax), np.angle(np.fft.fftshift(transfer_function)), label="phase")
    plt.grid()
    plt.xlabel("frequency [Hz]")
    plt.ylabel("transfer function")
    plt.legend()

plt.show()
#
# data = pd.DataFrame(columns=("time", "v [m/s]"))
#
#
#
#

collected_v = []
collected_time = []
collected_doppler_shift = []

for File in File_List:
    print(File)

    # now read the real measurment data:
    real_measurement_fwd, real_measurement_bwd, nco_frequency, time_stamps = read_doppler(File)
    print("test01")
    print(real_measurement_fwd[0].shape)

    # read data and perform DC blocks:
    # data from the 'noise only' sensor:
    # (doppler, noise) matches real_measurement_fwd[0], real_measurement_fwd[1]
    noise_sensor_fwd_iq = real_measurement_fwd[1] - np.mean(real_measurement_fwd[1], axis=0)

    # this sensor will later pick up doppler signals (here noise only, too, because tx was deativated):
    doppler_sensor_fwd_iq = real_measurement_fwd[0] - np.mean(real_measurement_fwd[0], axis=0)

    time = time_stamps

    # calculate spectra. Here, arrays of 1D-FFTs alon the time axis are calculated, in contrast to 2D-FFTs that will be used later for the
    # doppler evaluation:
    noise_sensor_spectra = np.fft.fft(noise_sensor_fwd_iq, n_fft, axis=-1)

    doppler_sensor_spectra = np.fft.fft(doppler_sensor_fwd_iq, n_fft, axis=-1)

    # make a 2D-spectrum from the raw doppler data for comparison:
    raw_2d_spec = np.fft.fft(doppler_sensor_spectra, n_fft, axis=0)

    # subtract EMI data:
    cleaned_spectra = doppler_sensor_spectra - transfer_function * noise_sensor_spectra

    cleaned_iq = np.fft.ifft(cleaned_spectra, n_fft, axis=-1)

    # finsh 2D-Spectrum calculation here, too:
    clean_2d_spec = np.fft.fft(cleaned_spectra, n_fft, axis=0)

    #
    if MAKE_PLOTS:
        fig2 = plt.figure()
        plt.title("cleaned doppler spectrum " + str(sensor_index))
        plt.imshow(np.abs(np.transpose(np.fft.fftshift(clean_2d_spec))), aspect="auto", vmax=15e3)
        plt.xlabel("reflection shift axis [fft bins]")
        plt.ylabel("A-Scan frequency axis [fft bins]")
        plt.colorbar()

    # for k in range(0, 80, 20):
    #    pass
    # sensor 4: 10:30

    # analyze_speed(cleaned_iq[:, k:k+10], label=str(k) + ":" + str(k + 10))

    # fig4, v, t, doppler_shift = analyze_speed(doppler_sensor_fwd_iq[:, 20:30], label="no cleaning")

    fig4a, v, t, doppler_shift = analyze_speed(cleaned_iq[:, 20:30], label="full")

    collected_v = np.append(collected_v, v)
    offset = collected_time[-1] if len(collected_time) > 0 else 0
    collected_time = np.append(collected_time, t + offset)
    collected_doppler_shift = np.append(collected_doppler_shift, doppler_shift)

    if MAKE_PLOTS:
        PPT_File.Add_two_Picture_Slide(
            fig2,
            fig4a,
            os.path.basename(File),
            Image_Pos01=[0, 1.0],
            Image_Pos02=[6.5, 1.0],
            Title_Pos=[0.5, 0.1, 0.5, 0.5],
            Font=30,
        )

    print("cleaned iq shape")
    print(cleaned_iq.shape)

#

filling_levels = np.arange(0, 1.01, 0.1)
mean_v = np.mean(collected_v)
volume_flows = np.array([calc_volume_flow(mean_v, fl) for fl in filling_levels])


plt.figure()
plt.plot(filling_levels, volume_flows, marker="o")
plt.xlabel("Filling Level Fraction")
plt.ylabel("Volume Flow [m³/h]")
plt.title("Volume Flow vs. Filling Level Fraction")
plt.grid(True)
plt.show()


# Calculate volume flow limits for y-axis 2
v_min, v_max = -0.25, 1.0
filling_level = 0.5

vol_flow_min = calc_volume_flow(v_min, filling_level)
vol_flow_max = calc_volume_flow(v_max, filling_level)

fig_x = plt.figure("velocity", figsize=(16, 9))
sc = plt.scatter(
    collected_time / 60,
    collected_v,
    c=np.abs(collected_doppler_shift),
    vmin=200,
    vmax=6000,
    alpha=0.5,
    s=2,
    label="doppler velocity",
)
ax1 = plt.gca()
ax1.set_xlabel("Time [min]")
ax1.set_ylabel(r"$v_{doppler}$ [m/s]")
ax1.set_ylim([v_min, v_max])
ax1.grid(True)

# Second y-axis for volume flow
ax2 = ax1.twinx()
volume_flow = [calc_volume_flow(v, filling_level) for v in collected_v]
ax2.plot(
    collected_time / 60,
    volume_flow,
    color="black",
    alpha=0.0,
    label="Volume flow estimation (0.5 filling level)",
)
ax2.set_ylabel("Volume flow estimation [m³/h]", color="black")
ax2.tick_params(axis="y", labelcolor="black")

ax2.set_ylim([vol_flow_min, vol_flow_max])

plt.show()


print(collected_v)
volume_flow = calc_volume_flow(mean_v, 0.5, log=True)
