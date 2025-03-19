"""
Benchmarker compares predicted flow values with ground-truth data and creates
a benchmark report.

Author(s): Phillip Booker
"""


import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import kurtosis, skew, pearsonr, spearmanr
from math import sqrt
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Table,
    TableStyle,
    Spacer,
    Paragraph,
    Image,
)
from reportlab.lib.enums import TA_JUSTIFY
from datetime import datetime
import os


class Benchmarker:
    """
    Benchmarker compares predicted flow values with ground-truth data and creates
    a benchmark report.

    integrate_segment (method): integrate predicted flows according to ground-truth timestamps
    plot_data (method): plots the predicted flows and ground-truth data
    compute_statistics (method): computes descriptive and correlated statistics
    create_pdf (method): creates pdf report document
    benchmark_prediction (method): initializes the benchmark process
    """

    def integrate_segment(
        self, X_time: np.ndarray, X_vals: np.ndarray, y_time: np.ndarray
    ) -> np.ndarray:
        """
        Integrate the embedding sectionwise according to timestamps of prediction
        and ground-truth. For example, all predictions between (n-1)-th to n-th
        ground-truth time stamp are integrated.

        X_time (np.ndarray): input timestamps
        X_vals (np.ndarray): input values
        y_time (np.ndarray): target timestamps

        return: X_vals_integrated (np.ndarray)
        """

        X_vals_integrated = np.empty(y_time.shape[0])

        for separator_measurement_idx in range(
            y_time.shape[0]
        ):  # Loop through all separator measurements
            # Find time range (min_time, max_time)
            min_time = (
                0.0
                if separator_measurement_idx == 0
                else y_time[separator_measurement_idx - 1]
            )
            max_time = y_time[separator_measurement_idx]

            # Select corresponding values in time range
            condition = (X_time >= min_time) & (X_time < max_time)
            current_X_time, current_X_vals_embedded = (
                X_time[condition],
                X_vals[condition],
            )

            # Integrate corresponding values in time range
            X_vals_integrated[separator_measurement_idx] = np.trapz(
                current_X_vals_embedded, current_X_time, axis=0
            )

        return X_vals_integrated

    def plot_data(
        self,
        X_times: np.ndarray,
        X_vals: np.ndarray,
        y_times: np.ndarray,
        y_pred: np.ndarray,
        y_vals: np.ndarray,
    ) -> None:
        """
        Plots the predicted flows and ground-truth data and saves the figure temporarily.

        X_times (np.ndarray): input timestamps
        X_vals (np.ndarray): input values
        y_times (np.ndarray): target timestamps
        y_pred (np.ndarray): predicted values
        y_vals (np.ndarray): target values

        return: None
        """

        # Calculate range of plot
        xmin, xmax = np.min(X_times / 3600) + 1e-6, np.max(X_times / 3600)
        ymin, ymax = np.min(X_vals) - 0.1, np.max(X_vals) + 0.1

        plt.rcParams[
            "font.family"
        ] = "DejaVu Sans Mono"  # Set font according to pdf font

        # Create figure and axes objects
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1_twin = ax1.twinx()

        # Plot predicted flow rates
        ax1.plot(
            X_times / 3600,
            X_vals,
            color="grey",
            label="Prediction",
            alpha=1,
            linewidth=1.4,
        )
        ax1.set_xlabel("Time [h]", color="black")
        ax1.set_ylabel("Flow rate [m$^3$/h]", color="grey", rotation=270)
        ax1.tick_params(axis="y", labelcolor="grey")
        ax1.set_ylim([ymin, ymax])

        # Plot predicted separator data and ground-truth
        ax1_twin.plot(
            y_times / 3600,
            y_pred,
            "D",
            color="black",
            label="Ground-truth",
            linewidth=1.4,
        )

        ax1_twin.plot(
            y_times / 3600,
            y_vals,
            "--",
            color="black",
            label="Prediction",
            linewidth=1.4,
        )

        ax1_twin.set_ylabel("Volume [10$^3$ m$^3$]", color="black")
        ax1_twin.set_xlabel("Time [h]")
        ax1_twin.tick_params(axis="y", labelcolor="black")
        ax1_twin.grid(True, linewidth=1.5)
        ax1_twin.set_xlim([xmin, xmax])

        ax1.yaxis.set_ticks_position("right")
        ax1_twin.yaxis.set_ticks_position("left")

        ax1.yaxis.set_label_coords(1.095, 0.5)
        ax1_twin.yaxis.set_label_coords(-0.15, 0.5)

        plt.legend()

        # Plot histogram of predicted flow values
        ax2.hist(
            X_vals,
            bins=30,
            color="black",
            edgecolor="grey",
            histtype="bar",
            alpha=1,
            orientation="horizontal",
        )
        ax2.set_ylabel("Flow rate [m$^3$/h]", color="black", rotation=270)
        ax2.set_ylim([ymin, ymax])

        # Set axis parameters for better visibility
        ax2.yaxis.set_ticks_position("right")
        ax2.yaxis.set_label_coords(1.095, 0.5)  # Move second axis
        ax2.tick_params(axis="both", which="major", width=1.4)  # Set major ticks
        ax2.tick_params(axis="both", which="minor", width=1)  # Set minor ticks
        ax2.grid(True, linewidth=1.2)
        ax2.set_xlabel("Counts [#]")

        ax1.spines["left"].set_linewidth(1.4)  # Left axis
        ax1.spines["right"].set_linewidth(1.4)  # Right axis
        ax1.spines["top"].set_linewidth(1.4)  # Top axis
        ax1.spines["bottom"].set_linewidth(1.4)  # Bottom axis
        ax2.spines["left"].set_linewidth(1.4)  # Left axis
        ax2.spines["right"].set_linewidth(1.4)  # Right axis
        ax2.spines["top"].set_linewidth(1.4)  # Top axis
        ax2.spines["bottom"].set_linewidth(1.4)  # Bottom axis
        ax1.tick_params(axis="both", which="major", width=1.4)  # Set major ticks
        ax1.tick_params(axis="both", which="minor", width=1)  # Set minor ticks
        ax2.tick_params(axis="both", which="major", width=1.4)  # Set major ticks
        ax2.tick_params(axis="both", which="minor", width=1)  # Set minor ticks
        ax2.spines["left"].set_linewidth(1.4)  # Left axis
        ax2.spines["right"].set_linewidth(1.4)  # Right axis
        ax2.spines["top"].set_linewidth(1.4)  # Top axis
        ax2.spines["bottom"].set_linewidth(1.4)  # Bottom axis

        plot_filename = "temp_plot_file.png"  # Filename for temporariliy created file

        plt.savefig(plot_filename, format="png")  # Save as png file

    def compute_statistics(
        self, X_vals: np.ndarray, y_pred: np.ndarray, y_vals: np.ndarray
    ) -> dict:
        """
        Computes descriptive and correlated statistics of inputs

        X_vals (np.ndarray): input values
        y_pred (np.ndarray): predicted values
        y_vals (np.ndarray): target values

        return: stats (dict)
        """

        stats = {}
        num_of_decimals = 3

        # Compute the descriptive statistics of X_vals (predicted flows)
        stats["count_X"] = len(X_vals)
        stats["mean_X"] = np.round(np.mean(X_vals), num_of_decimals)
        stats["median_X"] = np.round(np.median(X_vals), num_of_decimals)
        stats["std_X"] = np.round(np.std(X_vals), num_of_decimals)
        stats["min_X"] = np.round(np.min(X_vals), num_of_decimals)
        stats["max_X"] = np.round(np.max(X_vals), num_of_decimals)
        stats["percentile_25_X"] = np.round(np.percentile(X_vals, 25), num_of_decimals)
        stats["percentile_50_X"] = np.round(np.percentile(X_vals, 50), num_of_decimals)
        stats["percentile_75_X"] = np.round(np.percentile(X_vals, 75), num_of_decimals)
        stats["kurtosis_X"] = np.round(kurtosis(X_vals), num_of_decimals)
        stats["skewness_X"] = np.round(skew(X_vals), num_of_decimals)

        # Compute the descriptive statistics of y_pred (predicted separator)
        stats["count_pred"] = len(y_pred)
        stats["mean_y_pred"] = np.round(np.mean(y_pred), num_of_decimals)
        stats["median_y_pred"] = np.round(np.median(y_pred), num_of_decimals)
        stats["std_y_pred"] = np.round(np.std(y_pred), num_of_decimals)
        stats["min_y_pred"] = np.round(np.min(y_pred), num_of_decimals)
        stats["max_y_pred"] = np.round(np.max(y_pred), num_of_decimals)
        stats["percentile_25_y_pred"] = np.round(
            np.percentile(y_pred, 25), num_of_decimals
        )
        stats["percentile_50_y_pred"] = np.round(
            np.percentile(y_pred, 50), num_of_decimals
        )
        stats["percentile_75_y_pred"] = np.round(
            np.percentile(y_pred, 75), num_of_decimals
        )
        stats["kurtosis_y_pred"] = np.round(kurtosis(y_pred), num_of_decimals)
        stats["skewness_y_pred"] = np.round(skew(y_pred), num_of_decimals)

        # Compute the descriptive statistics of yvals (ground-truth)
        stats["count_test"] = len(y_vals)
        stats["mean_y_test"] = np.round(np.mean(y_vals), num_of_decimals)
        stats["median_y_test"] = np.round(np.median(y_vals), num_of_decimals)
        stats["std_y_test"] = np.round(np.std(y_vals), num_of_decimals)
        stats["min_y_test"] = np.round(np.min(y_vals), num_of_decimals)
        stats["max_y_test"] = np.round(np.max(y_vals), num_of_decimals)
        stats["percentile_25_y_test"] = np.round(
            np.percentile(y_vals, 25), num_of_decimals
        )
        stats["percentile_50_y_test"] = np.round(
            np.percentile(y_vals, 50), num_of_decimals
        )
        stats["percentile_75_y_test"] = np.round(
            np.percentile(y_vals, 75), num_of_decimals
        )
        stats["kurtosis_y_test"] = np.round(kurtosis(y_vals), num_of_decimals)
        stats["skewness_y_test"] = np.round(skew(y_vals), num_of_decimals)

        # Calculate Pearson correlation
        statistics, null = pearsonr(y_pred, y_vals)
        stats["pearson_corr"] = np.round(statistics, num_of_decimals)
        stats["pearson_null"] = null

        # Calculate Spearman correlation
        statistics, null = spearmanr(y_pred, y_vals)
        stats["spearman_corr"] = np.round(statistics, num_of_decimals)
        stats["spearman_null"] = null

        # Calculate RMS deviation
        rms = sqrt(np.mean((y_pred - y_vals) ** 2))
        stats["rms_deviation"] = np.round(rms, num_of_decimals)

        return stats

    def create_pdf(
        self,
        stats: dict,
        info: dict,
    ) -> None:
        """
        Creates the pdf document from stats

        stats (dict): descriptive and correlation statistics
        info (dict): dictionary with relevant document information.
        Keys: "department", "author",
        "document_identifier", "version", "dataset", "comments",
        and "report_name"

        return: None
        """

        # Unpack info dictionary
        department = info["department"]
        author = (info["author"],)
        document_identifier = info["document_identifier"]
        version = info["version"]
        dataset = info["dataset"]
        comments = info["comments"]
        report_name = info["report_name"]

        # Get current timestamp
        now = datetime.now()

        # Create doc template
        doc = SimpleDocTemplate(report_name, pagesize=A4)
        page_width, page_height = A4

        elements = []

        # Define style for pdf document
        styles = getSampleStyleSheet()

        heading_style = ParagraphStyle(
            "CustomStyle",
            parent=styles["Heading1"],
            fontName="Courier",
            fontSize=18,
            textColor=colors.black,
            spaceAfter=6,
        )

        paragraph_style = ParagraphStyle(
            "CustomStyle",
            parent=styles["Normal"],
            fontName="Courier",
            fontSize=11,
            textColor=colors.black,
            spaceAfter=0,
            alignment=TA_JUSTIFY,
        )

        table_style = TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.9, 0.9, 0.9)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("FONTNAME", (0, 0), (-1, -1), "Courier"),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
            ]
        )

        # Header of tables
        table_descriptive_data = [
            ["Metric", "X Data (Predicted)", "y Data (Predicted)", "y Data (Test)"]
        ]
        table_cross_correlation_data = [
            ["Metric", "Correlation", "p-Value/%rms", "Comments"]
        ]

        # Append descriptive statistics to table
        table_descriptive_data.append(
            ["Count", stats["count_X"], stats["count_pred"], stats["count_test"]]
        )
        table_descriptive_data.append(
            ["Mean", stats["mean_X"], stats["mean_y_pred"], stats["mean_y_test"]]
        )
        table_descriptive_data.append(
            [
                "Median",
                stats["median_X"],
                stats["median_y_pred"],
                stats["median_y_test"],
            ]
        )
        table_descriptive_data.append(
            [
                "25th Percentile",
                stats["percentile_25_X"],
                stats["percentile_25_y_pred"],
                stats["percentile_25_y_test"],
            ]
        )
        table_descriptive_data.append(
            [
                "50th Percentile",
                stats["percentile_50_X"],
                stats["percentile_50_y_pred"],
                stats["percentile_50_y_test"],
            ]
        )
        table_descriptive_data.append(
            [
                "75th Percentile",
                stats["percentile_75_X"],
                stats["percentile_75_y_pred"],
                stats["percentile_75_y_test"],
            ]
        )
        table_descriptive_data.append(
            ["Minimum", stats["min_X"], stats["min_y_pred"], stats["min_y_test"]]
        )
        table_descriptive_data.append(
            ["Maximum", stats["max_X"], stats["max_y_pred"], stats["max_y_test"]]
        )
        table_descriptive_data.append(
            [
                "Standard Deviation",
                stats["std_X"],
                stats["std_y_pred"],
                stats["std_y_test"],
            ]
        )
        table_descriptive_data.append(
            [
                "Kurtosis",
                stats["kurtosis_X"],
                stats["kurtosis_y_pred"],
                stats["kurtosis_y_test"],
            ]
        )
        table_descriptive_data.append(
            [
                "Skewness",
                stats["skewness_X"],
                stats["skewness_y_pred"],
                stats["skewness_y_test"],
            ]
        )

        # Add correlation statistics to table
        rel_rms = np.round(100 * stats["rms_deviation"] / stats["mean_y_test"], 1)
        table_cross_correlation_data.append(
            [
                "Pearson",
                stats["pearson_corr"],
                f"{stats['pearson_null']:.3e}",
                "Correlation of X and y",
            ]
        )
        table_cross_correlation_data.append(
            [
                "Spearman",
                stats["spearman_corr"],
                f"{stats['spearman_null']:.3e}",
                "Monotonicity of X and y",
            ]
        )
        table_cross_correlation_data.append(
            [
                "RMS Deviation",
                stats["rms_deviation"],
                f"{rel_rms}%",
                "RMS error of X and y",
            ]
        )

        # Load plot image
        plot_filename = "temp_plot_file.png"
        plot_image = Image(
            plot_filename, width=540, height=180
        )  # Scale image if needed

        # Creative descriptive statistics table
        table_descriptive = Table(
            table_descriptive_data,
            colWidths=[
                0.2 * page_width,
                0.2 * page_width,
                0.2 * page_width,
                0.2 * page_width,
            ],
        )
        table_descriptive.setStyle(table_style)

        # Creative correlation statistics table
        table_cross_correlation = Table(
            table_cross_correlation_data,
            colWidths=[
                0.2 * page_width,
                0.15 * page_width,
                0.15 * page_width,
                0.3 * page_width,
            ],
        )
        table_cross_correlation.setStyle(table_style)

        # Add elements to document list
        elements.append(
            Paragraph(
                f'<b>Benchmark Report - {now.strftime("%Y-%m-%d")}</b>', heading_style
            )
        )
        elements.append(Paragraph(f"<b>Department:</b> {department}", paragraph_style))
        elements.append(
            Paragraph(
                f"<b>Document Identifier:</b> {document_identifier} ({version})",
                paragraph_style,
            )
        )
        elements.append(Paragraph(f"<b>Author(s):</b> {author}", paragraph_style))
        elements.append(Paragraph(f"<b>Dataset:</b> {dataset}", paragraph_style))
        elements.append(Paragraph(f"<b>Comments:</b> {comments}", paragraph_style))
        elements.append(
            Paragraph(
                f'<b>Timestamp:</b> {now.strftime("%Y-%m-%d %H:%M:%S")}',
                paragraph_style,
            )
        )
        elements.append(Spacer(1, 12))
        elements.append(table_descriptive)
        elements.append(Spacer(1, 12))
        elements.append(plot_image)
        elements.append(Spacer(1, 12))
        elements.append(table_cross_correlation)
        elements.append(Spacer(1, 12))

        # Add test results to document list
        max_correlation, max_rms = 0.05, 20

        quality = (
            "Test passed successfully (correlation found)"
            if (stats["pearson_null"] < max_correlation and rel_rms < max_rms)
            else "Test failed (no correlation found)"
        )
        elements.append(Paragraph(f"<b>{quality}</b>", paragraph_style))

        # Build document and remove temp plot
        doc.build(elements)
        os.remove(plot_filename)

    def benchmark_prediction(
        self,
        X_times: np.ndarray,
        X_vals: np.ndarray,
        y_times: np.ndarray,
        y_vals: np.ndarray,
        info: dict,
    ) -> None:
        """
        Performs the benchmark test with the predicted values and ground-truth

        X_times (np.ndarray): input timestamps
        X_vals (np.ndarray): input values
        y_times (np.ndarray): target timestamps
        y_vals (np.ndarray): target values
        info (dict): dictionary with relevant document information.
        Keys: "department", "author", "document_identifier",
        "version", "dataset", "comments", and "report_name"

        return: None
        """

        # Calculate prediction
        y_pred = self.integrate_segment(X_times, X_vals, y_times)

        # Plot data
        self.plot_data(X_times, X_vals, y_times, y_pred, y_vals)

        # Calculate statistics
        stats = self.compute_statistics(X_vals, y_pred, y_vals)

        # Create and save pdf file
        self.create_pdf(
            stats,
            info,
        )

        print("PDF created successfully")
