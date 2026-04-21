"""This module contains the AutoCalibrationModel class and related functions"""

import datetime
import logging

import matplotlib.dates as mdates
import mlflow
import numpy as np
import pandas as pd
import polars as pl
from matplotlib import pyplot as plt
from scipy.stats import pearsonr

from flowanalyzer.autocalibration.core.reference_filtering import (
    segmentwise_timebased_moving_average,
)
from flowanalyzer.constants import MIN_DENSITY_THRESHOLD_PER_PHASE, SECONDS_IN_HOUR
from flowanalyzer.data.flow.flowdata import FlowData


def baseline_estimation(flowdata_references: dict[str, np.ndarray]) -> dict[str, float]:
    """
    Create a baseline estimation by using the reference flow data. This can be used to compare
    the performance of the AutoCalibrationModel against a simple baseline.

    Args:
        flowdata_references (dict): Dictionary containing the reference flow data.
    Returns:
        dict: A dictionary containing the baseline flow estimation per phase.
    """
    baseline_estimations = {}
    for phase, flowdata in flowdata_references.items():
        baseline_estimations[phase] = np.mean(flowdata)
    return baseline_estimations


def calculate_evaluation_metrics(
    estimated_flowrates: dict[str, np.ndarray],
    references_flowrates: dict[str, np.ndarray],
    baseline_estimation: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """
    Evaluate the flow estimations against the reference data. Calculate metrics such as RMS error,
    MAE, relative MAE, and correlation. Optionally compare against a baseline estimation.
    Args:
        estimated_flowrates (dict[str, np.ndarray]): The flow estimations for each phase as numpy
            arrays.
        references_flowrates (dict[str, np.ndarray]): The reference flow data for each phase as
            numpy arrays.
        baseline_estimation (dict[str, float] | None): Optional baseline estimation for comparison.
    Returns:
        dict: A dictionary containing evaluation metrics such as RMS and correlation.
    """

    estimation_results = {}
    for phase, flowdata_estimations_per_phase in estimated_flowrates.items():
        if len(flowdata_estimations_per_phase) > 1:
            err = np.squeeze(flowdata_estimations_per_phase) - np.squeeze(
                references_flowrates[phase]
            )
            rms = np.sqrt(np.mean(err**2))

            mae = np.mean(np.abs(err))

            rel_mae = mae / np.mean(references_flowrates[phase])

            estimation_results[phase] = {"rms": rms}
            corr, p_value = pearsonr(
                np.squeeze(flowdata_estimations_per_phase), np.squeeze(references_flowrates[phase])
            )
            estimation_results[phase]["mae"] = mae
            estimation_results[phase]["rel_mae"] = rel_mae

            estimation_results[phase]["correlation"] = corr
            estimation_results[phase]["p_value"] = p_value

            if baseline_estimation is not None and phase in baseline_estimation:
                baseline_mae = np.mean(
                    np.abs(baseline_estimation[phase] - references_flowrates[phase])
                )
                rel_baseline_mae = baseline_mae / np.mean(references_flowrates[phase])
                improvement_over_baseline = rel_baseline_mae - rel_mae
                estimation_results[phase]["rel_mae_improvement_vs_baseline"] = (
                    100 * improvement_over_baseline
                )
        else:
            estimation_results[phase] = {"rms": np.nan, "correlation": np.nan, "p_value": np.nan}

    return estimation_results


def _calculate_training_histogram(
    train_ref_phase1: np.ndarray,
    train_ref_phase2: np.ndarray,
    phase1_bins: np.ndarray,
    phase2_bins: np.ndarray,
    min_density_threshold_phase1: float,
    min_density_threshold_phase2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate binary mask of trained areas based on training data density.

    Args:
        train_ref_phase1: Training data for first phase (X-axis)
        train_ref_phase2: Training data for second phase (Y-axis)
        phase1_bins: Bin edges for X-axis
        phase2_bins: Bin edges for Y-axis
        min_density_threshold_phase1: Minimum density (as fraction of max) to consider area as
            trained for phase1
        min_density_threshold_phase2: Minimum density (as fraction of max) to consider area as
            trained for phase2

    Returns:
        Tuple of (histogram, binary mask) indicating trained areas
    """
    # Create 2D histogram of training data
    h, _, _ = np.histogram2d(train_ref_phase1, train_ref_phase2, bins=[phase1_bins, phase2_bins])

    bin_width_phase1 = phase1_bins[1] - phase1_bins[0]
    bin_width_phase2 = phase2_bins[1] - phase2_bins[0]

    combined_threshold = max(
        min_density_threshold_phase1
        * bin_width_phase1
        * min_density_threshold_phase2
        * bin_width_phase2,
        1,
    )
    trained_mask = h >= combined_threshold

    return h, trained_mask


def _calculate_error_grid(
    ref_phase1: np.ndarray,
    ref_phase2: np.ndarray,
    errors: np.ndarray,
    phase1_bins: np.ndarray,
    phase2_bins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate binned error statistics.

    Args:
        ref_phase1: Reference data for first phase (X-axis)
        ref_phase2: Reference data for second phase (Y-axis)
        errors: Error values for each data point
        phase1_bins: Bin edges for X-axis
        phase2_bins: Bin edges for Y-axis

    Returns:
        Tuple of (error_grid, count_grid) with mean errors and sample counts per bin
    """
    bins = len(phase1_bins) - 1

    # Initialize arrays for binned statistics
    error_grid = np.full((bins, bins), np.nan)
    count_grid = np.zeros((bins, bins))

    # Assign each point to a bin and accumulate errors
    x_indices = np.digitize(ref_phase1, phase1_bins) - 1
    y_indices = np.digitize(ref_phase2, phase2_bins) - 1

    # Clip indices to valid range
    x_indices = np.clip(x_indices, 0, bins - 1)
    y_indices = np.clip(y_indices, 0, bins - 1)

    # Calculate mean error per bin
    for i in range(len(errors)):
        xi, yi = x_indices[i], y_indices[i]
        if np.isnan(error_grid[yi, xi]):
            error_grid[yi, xi] = errors[i]
            count_grid[yi, xi] = 1
        else:
            error_grid[yi, xi] = (error_grid[yi, xi] * count_grid[yi, xi] + errors[i]) / (
                count_grid[yi, xi] + 1
            )
            count_grid[yi, xi] += 1

    return error_grid, count_grid


def plot_error_distribution(  # noqa: PLR0915, PLR0912, C901
    test_reference_dict: dict[str, np.ndarray],
    test_estimations_dict: dict[str, np.ndarray],
    error_phase: str,
    phase1: str = "gas",
    phase2: str = "liquid",
    train_reference_dict: dict[str, np.ndarray] | None = None,
    bins: int = 30,
    error_type: str = "absolute",
    logger: logging.Logger | None = None,
) -> plt.Figure | None:
    """
    Plot 2D error distribution showing how errors vary across flow regimes.

    Args:
        test_reference_dict: Dictionary with phase keys containing test reference arrays
        test_estimations_dict: Dictionary with phase keys containing test estimation arrays
        error_phase: Phase for which the errors are calculated
        phase1: First phase for X-axis (default: "gas")
        phase2: Second phase for Y-axis (default: "liquid")
        train_reference_dict: Optional dictionary with training reference data to show trained areas
        bins: Number of bins for 2D histogram (default: 30)
        error_label: Label for the error metric (default: "MAE")
        logger: Optional logger for warnings
        min_density_threshold: Minimum density threshold for trained areas (default: 0.05)
    Returns:
        Matplotlib figure showing 2D error distribution across flow regimes.
    """

    # Extract flowrates for 2D binning (X and Y axes)
    if phase1 not in test_reference_dict:
        print(f"Warning: Phase {phase1} not found in reference data")
        return
    if phase2 not in test_reference_dict:
        print(f"Warning: Phase {phase2} not found in reference data")
        return

    ref_phase1 = test_reference_dict[phase1]
    ref_phase2 = test_reference_dict[phase2]
    min_density_threshold_phase1 = MIN_DENSITY_THRESHOLD_PER_PHASE[phase1]
    min_density_threshold_phase2 = MIN_DENSITY_THRESHOLD_PER_PHASE[phase2]

    if error_phase not in test_estimations_dict or error_phase not in test_reference_dict:
        print(f"Warning: Error phase {error_phase} not found in estimations or reference data")
        return

    if error_type == "relative":
        errors = 100 * (
            np.abs(test_estimations_dict[error_phase] - test_reference_dict[error_phase])
            / test_reference_dict[error_phase]
        )
        error_label = "Relative Error [%]"
    else:
        errors = np.abs(test_estimations_dict[error_phase] - test_reference_dict[error_phase])
        error_label = "Absolute Error"

    if len(ref_phase1) != len(errors) or len(ref_phase2) != len(errors):
        if logger:
            logger.warning("Length of errors does not match reference data length")
        else:
            print("Warning: Length of errors does not match reference data length")
        return

    # Calculate percentiles for colormap limits (robust to outliers)
    error_vmin = np.percentile(errors, 3)
    error_vmax = np.percentile(errors, 97)

    # Create 2D bins and calculate average error in each bin
    # Define bin edges
    # Calculate percentiles for colormap limits (robust to outliers)
    phase1_vmin = np.percentile(ref_phase1, 0.5)
    phase1_vmax = np.percentile(ref_phase1, 99.5)
    phase2_vmin = np.percentile(ref_phase2, 0.5)
    phase2_vmax = np.percentile(ref_phase2, 99.5)
    phase1_bins = np.linspace(phase1_vmin, phase1_vmax, bins + 1)
    phase2_bins = np.linspace(phase2_vmin, phase2_vmax, bins + 1)
    # Calculate error grid using helper function
    error_grid, count_grid = _calculate_error_grid(
        ref_phase1=ref_phase1,
        ref_phase2=ref_phase2,
        errors=errors,
        phase1_bins=phase1_bins,
        phase2_bins=phase2_bins,
    )

    # Calculate trained mask if training data is provided
    trained_mask = None
    if train_reference_dict is not None:
        if phase1 in train_reference_dict and phase2 in train_reference_dict:
            train_ref_phase1 = train_reference_dict[phase1]
            train_ref_phase2 = train_reference_dict[phase2]
            _, trained_mask = _calculate_training_histogram(
                train_ref_phase1=train_ref_phase1,
                train_ref_phase2=train_ref_phase2,
                phase1_bins=phase1_bins,
                phase2_bins=phase2_bins,
                min_density_threshold_phase1=min_density_threshold_phase1,
                min_density_threshold_phase2=min_density_threshold_phase2,
            )

    # Create figure with 3 subplots
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    # Mask bins with no data
    error_grid_masked = np.ma.masked_where(np.isnan(error_grid), error_grid)

    # Overlay trained mask if available
    if trained_mask is not None:
        # Show untrained areas with semi-transparent overlay
        untrained_mask = ~trained_mask
        ax1.contourf(
            phase1_bins[:-1],
            phase2_bins[:-1],
            untrained_mask.T,
            levels=[0.5, 1.5],
            colors=["gray"],
            alpha=0.2,
        )
        ax1.contour(
            phase1_bins[:-1],
            phase2_bins[:-1],
            trained_mask.T,
            levels=[0.5],
            colors=["green"],
            linewidths=2,
            linestyles="--",
        )

    im1 = ax1.pcolormesh(
        phase1_bins,
        phase2_bins,
        error_grid_masked,
        cmap="hot_r",
        shading="flat",
        vmin=error_vmin,
        vmax=error_vmax,
    )
    ax1.set_xlabel(f"{phase1.capitalize()} Flowrate [m³/h]")
    ax1.set_ylabel(f"{phase2.capitalize()} Flowrate [m³/h]")
    title_suffix = "\n(Gray areas = untrained regions)" if trained_mask is not None else ""
    ax1.set_title(
        f"{error_phase.capitalize()} {error_label}\nAveraged per Flow Regime{title_suffix}"
    )
    ax1.grid(True, alpha=0.3)
    plt.colorbar(im1, ax=ax1, label=error_label)

    count_grid[count_grid == 0] = np.nan  # Avoid division by zero in percentage calculation
    perc_grid = count_grid / np.nansum(count_grid)
    im2 = ax2.pcolormesh(phase1_bins, phase2_bins, perc_grid, cmap="Blues", shading="flat")

    # Plot 2: Sample density (to show where data is sparse)
    # Overlay trained mask if available
    if trained_mask is not None:
        untrained_mask = ~trained_mask
        ax2.contourf(
            phase1_bins[:-1],
            phase2_bins[:-1],
            untrained_mask.T,
            levels=[0.5, 1.5],
            colors=["gray"],
            alpha=0.2,
        )
        ax2.contour(
            phase1_bins[:-1],
            phase2_bins[:-1],
            trained_mask.T,
            levels=[0.5],
            colors=["green"],
            linewidths=2,
            linestyles="--",
        )

    ax2.set_xlabel(f"{phase1.capitalize()} Flowrate [m³/h]")
    ax2.set_ylabel(f"{phase2.capitalize()} Flowrate [m³/h]")
    title_suffix = "\n(Gray areas = untrained regions)" if trained_mask is not None else ""
    ax2.set_title(f"Sample Density per Bin \n{title_suffix}")
    ax2.grid(True, alpha=0.3)
    plt.colorbar(im2, ax=ax2, label="Sample Count")

    # Plot 3: Scatter plot with error color coding
    # Overlay trained mask if available
    if trained_mask is not None:
        untrained_mask = ~trained_mask
        ax3.contourf(
            phase1_bins[:-1],
            phase2_bins[:-1],
            untrained_mask.T,
            levels=[0.5, 1.5],
            colors=["gray"],
            alpha=0.2,
        )
        ax3.contour(
            phase1_bins[:-1],
            phase2_bins[:-1],
            trained_mask.T,
            levels=[0.5],
            colors=["green"],
            linewidths=2,
            linestyles="--",
        )

    scatter = ax3.scatter(
        ref_phase1,
        ref_phase2,
        c=errors,
        cmap="hot_r",
        s=10,
        alpha=0.6,
        vmin=error_vmin,
        vmax=error_vmax,
    )
    ax3.set_xlabel(f"{phase1.capitalize()} Flowrate [m³/h]")
    ax3.set_ylabel(f"{phase2.capitalize()} Flowrate [m³/h]")
    title_suffix = "\n(Gray areas = untrained regions)" if trained_mask is not None else ""
    ax3.set_title(f"{error_phase.capitalize()} {error_label}\nRaw Data Points\n{title_suffix}")
    ax3.grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=ax3, label=error_label)
    fig.tight_layout()

    return fig


def plot_train_area(
    reference: dict[str, np.ndarray],
    phase1: str = "gas",
    phase2: str = "liquid",
    bins: int = 50,
) -> plt.Figure | None:
    """
    Plot 2D coverage map of training data in gas-liquid flowrate space.

    Args:
        reference: Dictionary with phase keys ('gas', 'oil', 'water' and eventually 'liquid')
            containing lists of flow objects with flowrate attributes
        phase1: First phase for X-axis (default: "gas")
        phase2: Second phase for Y-axis (default: "liquid")
        bins: Number of bins for 2D histogram (default: 50)
    Returns:
        Matplotlib figure showing 2D density of training data with trained areas highlighted.
    """
    # Extract flowrates
    if phase1 in reference:
        rates1 = reference[phase1]
        min_density_threshold_phase1 = MIN_DENSITY_THRESHOLD_PER_PHASE[phase1]
    else:
        print(f"Warning: No {phase1} data found in reference")
        return

    # Handle liquid: either direct or combine oil + water
    if phase2 in reference:
        rates2 = reference[phase2]
        min_density_threshold_phase2 = MIN_DENSITY_THRESHOLD_PER_PHASE[phase2]
    else:
        print(f"Warning: No {phase2} data found in reference")
        return

    # Ensure same length for gas and liquid
    min_len = min(len(rates1), len(rates2))
    rates1 = rates1[:min_len]
    rates2 = rates2[:min_len]

    if len(rates1) == 0:
        print("Warning: No data to plot")
        return

    # Create 2D bins and calculate average error in each bin
    # Define bin edges
    # Calculate percentiles for colormap limits (robust to outliers)
    phase1_vmin = np.percentile(rates1, 0.5)
    phase1_vmax = np.percentile(rates1, 99.5)
    phase2_vmin = np.percentile(rates2, 0.5)
    phase2_vmax = np.percentile(rates2, 99.5)
    phase1_bins = np.linspace(phase1_vmin, phase1_vmax, bins + 1)
    phase2_bins = np.linspace(phase2_vmin, phase2_vmax, bins + 1)

    hist, trained_mask = _calculate_training_histogram(
        train_ref_phase1=rates1,
        train_ref_phase2=rates2,
        phase1_bins=phase1_bins,
        phase2_bins=phase2_bins,
        min_density_threshold_phase1=min_density_threshold_phase1,
        min_density_threshold_phase2=min_density_threshold_phase2,
    )
    # Create 2D histogram to identify trained areas
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))

    hist[hist == 0] = np.nan  # Mask bins with no data for better visualization
    im = ax.pcolormesh(
        phase1_bins,
        phase2_bins,
        hist.T,
        cmap="YlOrRd",
        shading="flat",
        edgecolors="k",
        linewidth=0.5,
    )
    ax.set_xlabel(f"{phase1.capitalize()} Flowrate [m³/h]")
    ax.set_ylabel(f"{phase2.capitalize()} Flowrate [m³/h]")
    ax.set_title("Training Data Density Map \n(Gray areas = untrained regions)")
    plt.colorbar(im, ax=ax, label="Sample Count")
    ax.grid(True, alpha=0.3)

    # Find the extent of trained areas for axis adjustment
    trained_x_indices, trained_y_indices = np.where(trained_mask)
    if len(trained_x_indices) > 0 and len(trained_y_indices) > 0:
        # Add some padding (10% on each side)
        x_min_idx = max(0, trained_x_indices.min() - int(0.1 * bins))
        x_max_idx = min(bins - 1, trained_x_indices.max() + int(0.1 * bins))
        y_min_idx = max(0, trained_y_indices.min() - int(0.1 * bins))
        y_max_idx = min(bins - 1, trained_y_indices.max() + int(0.1 * bins))

        # Convert indices to actual flowrate values
        x_min = phase1_bins[x_min_idx]
        x_max = phase1_bins[x_max_idx + 1]
        y_min = phase2_bins[y_min_idx]
        y_max = phase2_bins[y_max_idx + 1]

    # Show untrained areas with semi-transparent overlay
    untrained_mask = ~trained_mask
    ax.contourf(
        phase1_bins[:-1],
        phase2_bins[:-1],
        untrained_mask.T,
        levels=[0.5, 1.5],
        colors=["gray"],
        alpha=0.2,
    )
    ax.contour(
        phase1_bins[:-1],
        phase2_bins[:-1],
        trained_mask.T,
        levels=[0.5],
        colors=["green"],
        linewidths=2,
        linestyles="--",
    )

    # Also adjust left plot to match
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    fig.tight_layout()

    return fig


def get_datetime_array(timestamps: np.ndarray):
    """
    Convert timestamps to datetime objects.

    Args:
        timestamps (np.ndarray): Array of timestamps in seconds since epoch.

    Returns:
        list: List of datetime objects.
    """
    return np.array(
        [
            datetime.datetime.fromtimestamp(int(ts), tz=datetime.UTC).replace(
                second=0, microsecond=0
            )
            for ts in timestamps
        ]
    )


def split_train_test(
    flowdata_estimations: dict[str, list[FlowData]],
    flowdata_references: dict[str, list[FlowData]],
    train_test_separation_date: datetime.datetime,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """
    Split the flow data into training and testing sets based on a separation date.
    Args:
        flowdata_estimations (dict): Dictionary containing the flow data estimations.
        flowdata_references (dict): Dictionary containing the reference flow data.
        train_test_separation_date (datetime): Date to separate training and testing data.
    Returns:
        train_estimations (dict): Dictionary containing training flow data estimations.
        test_estimations (dict): Dictionary containing testing flow data estimations.
        train_references (dict): Dictionary containing training flow data references.
        test_references (dict): Dictionary containing testing flow data references.
    """
    train_estimations = {}
    test_estimations = {}
    train_references = {}
    test_references = {}

    for phase in flowdata_estimations.keys():  # noqa PLC0206
        timestamps = np.array([flowdata.timestamp for flowdata in flowdata_estimations[phase]])
        estimated_flowrates = np.array(
            [flowdata.flowrate for flowdata in flowdata_estimations[phase]]
        )
        references_flowrates = np.array(
            [flowdata.flowrate for flowdata in flowdata_references[phase]]
        )

        datetime_timestamps = get_datetime_array(timestamps)
        test_mask = datetime_timestamps >= train_test_separation_date
        train_mask = ~test_mask

        test_estimations[phase] = estimated_flowrates[test_mask]
        train_estimations[phase] = estimated_flowrates[train_mask]

        test_references[phase] = references_flowrates[test_mask]
        train_references[phase] = references_flowrates[train_mask]
    return train_estimations, test_estimations, train_references, test_references


def log_evaluation_metrics(
    evaluation_metrics: dict,
    dataset_name: str,
    logger: logging.Logger | None = None,
):
    """
    Log the evaluation metrics to MLflow and optionally to a logger.
    Args:
        evaluation_metrics (dict): Dictionary containing evaluation metrics.
        dataset_name (str): Name of the dataset (e.g., "train" or "test").
        logger (logging.Logger, optional): Logger for logging messages. Defaults to None.
    """

    # Process the loaded results as needed
    for phase, results in evaluation_metrics.items():
        if logger is not None:
            logger.info(f"[{dataset_name.capitalize()}] Phase: {phase}")
        for metric, value in results.items():
            if logger is not None:
                logger.info(f" - {metric}: {value}")
            mlflow.log_metric(f"{phase}_{dataset_name}_{metric}", value)


def log_evaluation_figures(
    flowdata_estimations: dict[str, list[FlowData]],
    flowdata_references: dict[str, list[FlowData]],
    train_timestamps: None | dict[str, np.ndarray] = None,
):
    """
    Log evaluation figures to MLflow.
    Args:
        flowdata_estimations (dict): Dictionary containing the flow data estimations.
        flowdata_references (dict): Dictionary containing the reference flow data.
        train_timestamps (dict, optional): Dictionary containing training timestamps.
            Defaults to None.
    """
    fig, axs = plt.subplots(nrows=len(flowdata_estimations), ncols=1, figsize=(15, 6))
    for phase_idx, phase in enumerate(flowdata_estimations.keys()):
        timestamps = np.array([flowdata.timestamp for flowdata in flowdata_estimations[phase]])
        estimated_flowrates = np.array(
            [flowdata.flowrate for flowdata in flowdata_estimations[phase]]
        )
        references_flowrates = np.array(
            [flowdata.flowrate for flowdata in flowdata_references[phase]]
        )

        filtered_references_flowrates = segmentwise_timebased_moving_average(
            flowdata_list=flowdata_references[phase], filter_window_duration=SECONDS_IN_HOUR * 4
        )
        filtered_references_flowrates = np.array(
            [flowdata.flowrate for flowdata in filtered_references_flowrates]
        )

        axs[phase_idx].plot(
            get_datetime_array(timestamps),
            references_flowrates,
            color="darkgreen",
            marker="*",
            linestyle="",
            label="Reference",
        )
        axs[phase_idx].plot(
            get_datetime_array(timestamps),
            filtered_references_flowrates,
            color="lime",
            label="Reference (filtered)",
        )
        axs[phase_idx].plot(
            get_datetime_array(timestamps),
            estimated_flowrates,
            color="tab:orange",
            marker="*",
            linestyle="",
            label="Estimation",
        )

        # Mark training period in background if train_timestamps are provided
        if train_timestamps is not None and phase in train_timestamps:
            test_start_time = timestamps.min()
            test_stop_time = timestamps.max()
            if len(train_timestamps[phase]) > 0:
                train_datetime = get_datetime_array(train_timestamps[phase])

                # Convert test timestamps to datetime for comparison
                test_datetime_start = get_datetime_array(np.array([test_start_time]))[0]
                test_datetime_stop = get_datetime_array(np.array([test_stop_time]))[0]

                # Check if any training timestamps fall within the test period
                training_in_test_period = np.any(
                    (train_datetime >= test_datetime_start) & (train_datetime <= test_datetime_stop)
                )

                if training_in_test_period:
                    train_start = train_datetime.min()
                    train_end = train_datetime.max()
                    axs[phase_idx].axvspan(
                        train_start, train_end, alpha=0.2, color="green", label="Training period"
                    )

        axs[phase_idx].set_title(f"Phase: {phase}")
        date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
        axs[phase_idx].xaxis.set_major_formatter(date_format)
        axs[phase_idx].legend()
    fig.tight_layout()

    mlflow.log_figure(fig, artifact_file="flow_estimations.png")


def evaluate_estimations(
    flowdata_estimations: dict[str, list[FlowData]],
    flowdata_references: dict[str, list[FlowData]],
    train_run_id: str,
    logger: logging.Logger | None = None,
):
    """
    Evaluate the flow estimations against the reference data and log the evaluation metrics to
    MLflow and optionally to a logger.

    Args:
        flowdata_estimations (FlowData): The flow estimations to evaluate.
        flowdata_references (FlowData): The reference flow data to compare against.
        train_run_id (str): The MLflow run ID of the training run.
        logger (Logger | None): Logger for logging messages.

    """

    test_references = {
        phase: np.array([flowdata.flowrate for flowdata in phase_flowdata])
        for phase, phase_flowdata in flowdata_references.items()
    }
    test_estimations = {
        phase: np.array([flowdata.flowrate for flowdata in phase_flowdata])
        for phase, phase_flowdata in flowdata_estimations.items()
    }

    if train_run_id:
        # If no training reference data is available, try to load it from the training run artifacts
        try:
            train_df = pl.read_parquet(
                mlflow.artifacts.download_artifacts(
                    artifact_uri=f"runs:/{train_run_id}/train_dataset.parquet"
                )
            )
            train_references = {}
            train_timestamps = {}
            train_estimations = {}
            for phase in flowdata_estimations.keys():
                phase_df = train_df.select(
                    "timestamps", f"{phase}_flow_estimations", f"{phase}_flow_references"
                )
                phase_df = phase_df.drop_nulls()

                train_references[phase] = phase_df[f"{phase}_flow_references"].to_numpy()
                train_estimations[phase] = phase_df[f"{phase}_flow_estimations"].to_numpy()
                train_timestamps[phase] = phase_df["timestamps"].to_numpy()

            if logger is not None:
                logger.info("Loaded training reference data from training run artifacts")
        except Exception as e:
            if logger is not None:
                logger.warning(f"Could not load training reference data from artifacts: {e}")
            train_references = None
    if (
        train_run_id
        and train_references
        and all([len(phase_data) > 0 for phase_data in train_references.values()])
    ):
        baseline_estimations = baseline_estimation(flowdata_references=train_references)
        train_evaluation_metrics = calculate_evaluation_metrics(
            estimated_flowrates=train_estimations,
            references_flowrates=train_references,
            baseline_estimation=baseline_estimations,
        )
        log_evaluation_metrics(
            evaluation_metrics=train_evaluation_metrics,
            dataset_name="train",
            logger=logger,
        )
    else:
        baseline_estimations = baseline_estimation(flowdata_references=test_references)
        train_timestamps = None

    test_evaluation_metrics = calculate_evaluation_metrics(
        estimated_flowrates=test_estimations,
        references_flowrates=test_references,
        baseline_estimation=baseline_estimations,
    )
    log_evaluation_metrics(
        evaluation_metrics=test_evaluation_metrics,
        dataset_name="test",
        logger=logger,
    )

    for phase in train_references.keys():
        train_accuracy_fig = plot_error_distribution(
            test_reference_dict=train_references,
            test_estimations_dict=train_estimations,
            train_reference_dict=train_references if train_timestamps else None,
            error_phase=phase,
            phase1="gas",
            phase2="liquid",
            error_type="relative",
            bins=25,
            min_density_threshold=0.05,
            logger=logger,
        )
        if train_accuracy_fig is not None:
            mlflow.log_figure(
                train_accuracy_fig, artifact_file=f"train_error_distribution_{phase}.png"
            )
    log_evaluation_figures(
        flowdata_estimations=flowdata_estimations,
        flowdata_references=flowdata_references,
        train_timestamps=train_timestamps,
    )


def evaluate_estimations_train(
    flowdata_estimations: dict[str, list[FlowData]],
    flowdata_references: dict[str, list[FlowData]],
    logger: logging.Logger | None = None,
):
    """
    Evaluate the flow estimations against the reference data and log the evaluation metrics to
    MLflow and optionally to a logger.

    Args:
        flowdata_estimations (FlowData): The flow estimations to evaluate.
        flowdata_references (FlowData): The reference flow data to compare against.
        logger (Logger | None): Logger for logging messages.

    """

    train_references = {
        phase: np.array([flowdata.flowrate for flowdata in phase_flowdata])
        for phase, phase_flowdata in flowdata_references.items()
    }
    train_estimations = {
        phase: np.array([flowdata.flowrate for flowdata in phase_flowdata])
        for phase, phase_flowdata in flowdata_estimations.items()
    }

    baseline_estimations = baseline_estimation(flowdata_references=train_references)

    train_evaluation_metrics = calculate_evaluation_metrics(
        estimated_flowrates=train_estimations,
        references_flowrates=train_references,
        baseline_estimation=baseline_estimations,
    )

    train_area_fig = plot_train_area(
        reference=train_references,
        phase1="gas",
        phase2="liquid",
        bins=25,
        min_density_threshold=0.05,
    )
    mlflow.log_figure(train_area_fig, artifact_file="train_data_coverage.png")

    for phase in train_references.keys():
        train_accuracy_fig = plot_error_distribution(
            test_reference_dict=train_references,
            test_estimations_dict=train_estimations,
            train_reference_dict=train_references,
            error_phase=phase,
            phase1="gas",
            phase2="liquid",
            error_type="relative",
            bins=25,
            min_density_threshold=0.05,
            logger=logger,
        )
        mlflow.log_figure(train_accuracy_fig, artifact_file=f"train_error_distribution_{phase}.png")

    log_evaluation_metrics(
        evaluation_metrics=train_evaluation_metrics,
        dataset_name="train",
        logger=logger,
    )

    log_evaluation_figures(
        flowdata_estimations=flowdata_estimations,
        flowdata_references=flowdata_references,
    )


def save_evaluation_results(
    flowdata_estimations: dict[str, list[FlowData]],
    flowdata_references: dict[str, list[FlowData]],
    dataset_name: str,
    logger: logging.Logger | None = None,
):
    """
    Save the flow evaluation results to a file.

    Args:
        flowdata_estimations (dict): Dictionary containing the flow data estimations.
        flowdata_references (dict): Dictionary containing the reference flow data.
        dataset_name (str): Name of the dataset (e.g., "train" or "test").
        logger: A logger object to use for logging messages.
    """

    df = pd.DataFrame()
    for phase, phase_flowdata in flowdata_estimations.items():
        timestamps = np.array([flowdata.timestamp for flowdata in phase_flowdata])
        flow_estimations = np.array([flowdata.flowrate for flowdata in phase_flowdata])
        flow_references = np.array([flowdata.flowrate for flowdata in flowdata_references[phase]])

        phase_df = pd.DataFrame(
            {
                "timestamps": timestamps,
                f"{phase}_flow_estimations": flow_estimations,
                f"{phase}_flow_references": flow_references,
            }
        )
        df = pd.concat([df, phase_df], axis=0, ignore_index=True)
        df = df.sort_values("timestamps")
    mlflow.log_table(data=df, artifact_file=f"{dataset_name}_dataset.parquet")
