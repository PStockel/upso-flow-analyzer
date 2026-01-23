"""script to show and evaluate the results of the autocalibration test pipeline"""

import os
from datetime import datetime, timezone

import matplotlib.dates as mdates
import numpy as np
from matplotlib import pyplot as plt

from flowanalyzer.autocalibration.ops.evaluation import load_evaluation_results
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.utils import evaluate_estimations, get_datetime

if __name__ == "__main__":
    sensor_id = "rofm-n01-0006"
    separator_id = "LCU_Foster_Separator_801"

    output_base_path = os.getenv("OUTPUT_DATA_LOCATION")

    train_test_separation = datetime.strptime("2025-09-16 00:00:00", "%Y-%m-%d %H:%M:%S")
    train_test_separation = train_test_separation.replace(tzinfo=timezone.utc)

    data_path = get_joined_path(output_base_path, [sensor_id, separator_id])
    result_storage = create_data_storage(data_path)

    (timestamps, flow_estimations, flow_references, evaluation_results) = load_evaluation_results(
        result_storage
    )

    # Process the loaded results as needed
    for phase, results in evaluation_results.items():
        print(f"[Full] Phase: {phase}")
        for metric, value in results.items():
            print(f" - {metric}: {value}")

    test_estimations = {}
    train_estimations = {}
    test_references = {}
    train_references = {}

    for phase in flow_estimations.keys():
        test_estimations[phase] = flow_estimations[phase][
            get_datetime(timestamps[phase]) >= train_test_separation
        ]
        train_estimations[phase] = flow_estimations[phase][
            get_datetime(timestamps[phase]) < train_test_separation
        ]
        test_references[phase] = flow_references[phase][
            get_datetime(timestamps[phase]) >= train_test_separation
        ]
        train_references[phase] = flow_references[phase][
            get_datetime(timestamps[phase]) < train_test_separation
        ]

    test_evaluation_metrics = evaluate_estimations(estimated_flowrates=test_estimations, 
                                                   flow_references=test_references)
    train_evaluation_metrics = evaluate_estimations(estimated_flowrates=train_estimations, 
                                                    flow_references=train_references)

    # Process the loaded results as needed
    for phase, results in train_evaluation_metrics.items():
        print(f"[Train] Phase: {phase}")
        for metric, value in results.items():
            print(f" - {metric}: {value}")

    # Process the loaded results as needed
    for phase, results in test_evaluation_metrics.items():
        print(f"[Test] Phase: {phase}")
        for metric, value in results.items():
            print(f" - {metric}: {value}")

    plt.figure()
    for idx, (phase, phase_references) in enumerate(flow_references.items()):
        ax = plt.subplot(len(flow_references), 1, idx + 1)
        ax.plot(
            get_datetime(timestamps[phase]), phase_references, color="tab:orange", label="Reference"
        )
        ax.plot(
            get_datetime(timestamps[phase]), flow_estimations[phase], color="b", label="Estimation"
        )
        # if estimation_confidences[phase] is not None:
        #     plt.fill_between(
        #         get_datetime(timestamps[phase]),
        #         np.squeeze(ac_flow_estimations[phase]) - np.squeeze(
        #           estimation_confidences[phase]),
        #         np.squeeze(ac_flow_estimations[phase]) + np.squeeze(
        #           estimation_confidences[phase]),
        #         color="tab:blue",
        #         alpha=0.2,
        #     )
        ax.vlines(
            train_test_separation,
            ymin=0,
            ymax=np.max(phase_references) * 1.1,
            color="red",
            linestyle="--",
            label="Train/Test Separation",
        )

        ax.set_title(f"Phase: {phase}")
        date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
        ax.xaxis.set_major_formatter(date_format)
        ax.legend()

    plt.tight_layout()
    plt.show()
