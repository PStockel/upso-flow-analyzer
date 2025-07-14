"""Plot sensor data from a list of BScan objects."""

import matplotlib.pyplot as plt
import numpy as np

from flowanalyzer.data.sensordata.bscan import BScan


def plot_sensor_data(sensor_data: list[BScan], measurements: list[int] = [0, 5, 10]) -> plt.Figure:
    """
    Plot the elements from list of sensor data.

    Args:
        sensor_data: list of sensor data
        measurements: list of integers that represent the type of measurement

    Returns:
        fig [matplotlib.figure.Figure]: Figure of plotted sensor data
    """

    fig, ax = plt.subplots(
        len(measurements), len(sensor_data), figsize=(5 * len(sensor_data), 4 * len(measurements))
    )

    for bscan_idx, bscan in enumerate(sensor_data):
        for measurement_idx, measurement in enumerate(measurements):
            # ax[measurement_idx][bscan_idx].plot([],[], label='test')
            ax[measurement_idx][bscan_idx].imshow(
                np.abs(bscan.scan_data[measurement_idx, :, :]),
                aspect="auto",
                cmap="coolwarm",
                extent=[0, bscan.scan_data.shape[1], 0, bscan.scan_data.shape[2]],
                label="test",
            )
            ax[measurement_idx][bscan_idx].set_xlabel("Samples axis [#]")
            ax[measurement_idx][bscan_idx].set_ylabel("Ascan axis [#]")

            ax[measurement_idx][bscan_idx].text(
                200,
                100,
                f"Type: {measurement_idx} / Bscan: {bscan_idx}",
                color="black",
                fontsize=12,
            )

    plt.show()

    return fig
