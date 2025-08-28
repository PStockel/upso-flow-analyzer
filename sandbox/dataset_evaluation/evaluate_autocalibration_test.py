"""script to show and evaluate the results of the autocalibration test pipeline"""

import os

import matplotlib.dates as mdates
from matplotlib import pyplot as plt

from flowanalyzer.autocalibration.ops.autocalibration import load_evaluation_results
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.utils import get_datetime

if __name__ == "__main__":
    sensor_id = "rofm-emat-n01-0008"
    separator_id = "LCU_Foster_Separator_801"

    output_base_path = os.getenv("OUTPUT_DATA_LOCATION")

    data_path = get_joined_path(output_base_path, [sensor_id, separator_id])
    result_storage = create_data_storage(data_path)

    (timestamps, flow_estimations, flow_references, evaluation_results) = load_evaluation_results(
        result_storage
    )

    # Process the loaded results as needed
    for phase, results in evaluation_results.items():
        print(f"Phase: {phase}")
        for metric, value in results.items():
            print(f" - {metric}: {value}")

    plt.figure()
    for idx, (phase, phase_references) in enumerate(flow_references.items()):
        ax = plt.subplot(3, 1, idx + 1)
        ax.plot(get_datetime(timestamps[phase]), flow_estimations[phase], label="Estimation")
        ax.plot(get_datetime(timestamps[phase]), phase_references, label="Reference")
        ax.set_title(f"Phase: {phase}")
        date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
        ax.xaxis.set_major_formatter(date_format)
        ax.legend()

    plt.tight_layout()
    plt.show()

    saf = 0
