import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import kurtosis, skew, pearsonr, spearmanr
from math import sqrt
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Spacer, Paragraph, Image
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from datetime import datetime
import os
import utils

class Benchmarker():
        
    def segment_integration(self, X_time: np.ndarray, X_vals: np.ndarray, y_time: np.ndarray) -> np.ndarray:
        """
        Integrate the embedding sectionwise
        
        X_time (np.ndarray): input timestamps
        X_vals (np.ndarray): input values
        y_time (np.ndarray): target timestamps
        y_vals (np.ndarray): target values

        return: X_vals_integrated (np.ndarray)
        """

        X_vals_integrated = np.empty(y_time.shape[0])
    
        for separator_measurement_idx in range(y_time.shape[0]):
            
            min_time = 0.0 if separator_measurement_idx == 0 else y_time[separator_measurement_idx-1]
            max_time = y_time[separator_measurement_idx]
        
            condition = (X_time>=min_time) & (X_time<max_time)
            
            current_X_time, current_X_vals_embedded = X_time[condition], X_vals[condition]

            X_vals_integrated[separator_measurement_idx] = np.trapz(current_X_vals_embedded, current_X_time, axis=0)

        return X_vals_integrated

    def plot_data(self, X_time: np.ndarray, X_vals: np.ndarray, y_time: np.ndarray, y_pred: np.ndarray, y_vals: np.ndarray) -> None:
        """
        Plots the data and saves the figure temporarily
        
        X_time (np.ndarray): input timestamps
        X_vals (np.ndarray): input values
        y_time (np.ndarray): target timestamps
        y_vals (np.ndarray): target values

        return: None
        """

        xmin, xmax = np.min(X_time/3600)+1e-6, np.max(X_time/3600)
        ymin, ymax = np.min(X_vals)-0.1, np.max(X_vals)+0.1

        plt.rcParams['font.family'] = 'DejaVu Sans Mono'

        fig, (ax1, ax2) = plt.subplots(1,2, figsize=(12,4))
        ax1_twin = ax1.twinx()

        ax1.plot(X_times/3600, X_vals, color='grey', label="Prediction", alpha=1, linewidth=1.4)
        ax1.set_xlabel('Time [h]', color='black')  # Setze die Farbe der zweiten Y-Achse
        ax1.set_ylabel('Flow rate [m$^3$/h]', color='grey', rotation=270)  # Setze die Farbe der zweiten Y-Achse
        ax1.tick_params(axis='y', labelcolor='grey')  # Setze die Farbe der Y-Ticks
        ax1.set_ylim([ymin, ymax])

        ax1_twin.plot(y_times/3600, y_pred, 'D', color='black', label='Ground-truth', linewidth=1.4)
        ax1_twin.plot(y_times/3600, y_vals, '--', color='black', label='Prediction', linewidth=1.4)
        ax1_twin.set_ylabel('Volume [10$^3$ m$^3$]', color='black')  # Setze die Farbe der zweiten Y-Achse
        ax1_twin.set_xlabel('Time [h]')
        ax1_twin.tick_params(axis='y', labelcolor='black')
        ax1_twin.grid(True, linewidth=1.5)
        ax1_twin.set_xlim([xmin, xmax])
        
        ax1.yaxis.set_ticks_position('right')  # Primäre Y-Achse nach rechts verschieben
        ax1_twin.yaxis.set_ticks_position('left')   # Sekundäre Y-Achse nach links verschieben

        ax1.yaxis.set_label_coords(1.095, 0.5)  # ax1-Label nach rechts verschieben (1.1, 0.5 für vertikale Mitte)
        ax1_twin.yaxis.set_label_coords(-0.15, 0.5)  # ax2-Label nach links verschieben (-0.1, 0.5 für vertikale Mitte)

        plt.legend()

        ax2.hist(X_vals, bins=30, color='black', edgecolor='grey', histtype='bar', alpha=1, orientation="horizontal")
        ax2.set_ylabel('Flow rate [m$^3$/h]', color='black', rotation=270)  # Setze die Farbe der zweiten Y-Achse
        ax2.set_ylim([ymin, ymax])
        ax2.yaxis.set_ticks_position('right')

        ax2.yaxis.set_label_coords(1.095, 0.5)  # ax2-Label nach links verschieben (-0.1, 0.5 für vertikale Mitte)


        ax2.tick_params(axis='both', which='major', width=1.4)  # Ticks für Haupt-Ticks
        ax2.tick_params(axis='both', which='minor', width=1)  # Ticks für Neben-Ticks
        ax2.grid(True, linewidth=1.2)
        ax2.set_xlabel('Counts [#]')


        
        ax1.spines['left'].set_linewidth(1.4)  # Linke Achse
        ax1.spines['right'].set_linewidth(1.4)  # Rechte Achse
        ax1.spines['top'].set_linewidth(1.4)  # Oben
        ax1.spines['bottom'].set_linewidth(1.4)  # Unten
        ax2.spines['left'].set_linewidth(1.4)  # Linke Achse
        ax2.spines['right'].set_linewidth(1.4)  # Rechte Achse
        ax2.spines['top'].set_linewidth(1.4)  # Oben
        ax2.spines['bottom'].set_linewidth(1.4)  # Unten
        ax1.tick_params(axis='both', which='major', width=1.4)  # Ticks für Haupt-Ticks
        ax1.tick_params(axis='both', which='minor', width=1)  # Ticks für Neben-Ticks
        ax2.tick_params(axis='both', which='major', width=1.4)  # Ticks für Haupt-Ticks
        ax2.tick_params(axis='both', which='minor', width=1)  # Ticks für Neben-Ticks
        ax2.spines['left'].set_linewidth(1.4)  # Linke Achse
        ax2.spines['right'].set_linewidth(1.4)  # Rechte Achse
        ax2.spines['top'].set_linewidth(1.4)  # Oben
        ax2.spines['bottom'].set_linewidth(1.4)  # Unten

        plot_filename = "temp_plot_file.png"

        plt.savefig(plot_filename, format="png")
        
    def compute_statistics(self, X_vals: np.ndarray, y_pred: np.ndarray, y_vals: np.ndarray) -> dict:
        """
        Computes descriptive and correlated statistics of inputs
        
        X_time (np.ndarray): input timestamps
        X_vals (np.ndarray): input values
        y_time (np.ndarray): target timestamps
        y_vals (np.ndarray): target values

        return: stats (dict)
        """

        stats = {}
        num_of_decimals = 3

        stats['count_X'] = len(X_vals)
        stats['mean_X'] = np.round(np.mean(X_vals), num_of_decimals)
        stats['median_X'] = np.round(np.median(X_vals), num_of_decimals)
        stats['std_X'] = np.round(np.std(X_vals), num_of_decimals)
        stats['min_X'] = np.round(np.min(X_vals), num_of_decimals)
        stats['max_X'] = np.round(np.max(X_vals), num_of_decimals)
        stats['percentile_25_X'] = np.round(np.percentile(X_vals, 25), num_of_decimals)
        stats['percentile_50_X'] = np.round(np.percentile(X_vals, 50), num_of_decimals)
        stats['percentile_75_X'] = np.round(np.percentile(X_vals, 75), num_of_decimals)
        stats['kurtosis_X'] = np.round(kurtosis(X_vals), num_of_decimals)
        stats['skewness_X'] = np.round(skew(X_vals), num_of_decimals)

        stats['count_pred'] = len(y_pred)
        stats['mean_y_pred'] = np.round(np.mean(y_pred), num_of_decimals)
        stats['median_y_pred'] = np.round(np.median(y_pred), num_of_decimals)
        stats['std_y_pred'] = np.round(np.std(y_pred), num_of_decimals)
        stats['min_y_pred'] = np.round(np.min(y_pred), num_of_decimals)
        stats['max_y_pred'] = np.round(np.max(y_pred), num_of_decimals)
        stats['percentile_25_y_pred'] = np.round(np.percentile(y_pred, 25), num_of_decimals)
        stats['percentile_50_y_pred'] = np.round(np.percentile(y_pred, 50), num_of_decimals)
        stats['percentile_75_y_pred'] = np.round(np.percentile(y_pred, 75), num_of_decimals)
        stats['kurtosis_y_pred'] = np.round(kurtosis(y_pred), num_of_decimals)
        stats['skewness_y_pred'] = np.round(skew(y_pred), num_of_decimals)

        stats['count_test'] = len(y_vals)
        stats['mean_y_test'] = np.round(np.mean(y_vals), num_of_decimals)
        stats['median_y_test'] = np.round(np.median(y_vals), num_of_decimals)
        stats['std_y_test'] = np.round(np.std(y_vals), num_of_decimals)
        stats['min_y_test'] = np.round(np.min(y_vals), num_of_decimals)
        stats['max_y_test'] = np.round(np.max(y_vals), num_of_decimals)
        stats['percentile_25_y_test'] = np.round(np.percentile(y_vals, 25), num_of_decimals)
        stats['percentile_50_y_test'] = np.round(np.percentile(y_vals, 50), num_of_decimals)
        stats['percentile_75_y_test'] = np.round(np.percentile(y_vals, 75), num_of_decimals)
        stats['kurtosis_y_test'] = np.round(kurtosis(y_vals), num_of_decimals)
        stats['skewness_y_test'] = np.round(skew(y_vals), num_of_decimals)

        # Pearson und Spearman Korrelation
        statistics, null = pearsonr(y_pred, y_vals)
        stats['pearson_corr'] = np.round(statistics, num_of_decimals)
        stats['pearson_null'] = null

        statistics, null = spearmanr(y_pred, y_vals)
        stats['spearman_corr'] = np.round(statistics, num_of_decimals) 
        stats['spearman_null'] = null

        # RMS Abweichung
        rms = sqrt(np.mean((y_pred - y_vals) ** 2))
        stats['rms_deviation'] = np.round(rms, num_of_decimals)

        return stats

    def create_pdf(self, stats: dict, department: str='N/A', author: str='N/A', project_identifier: str='N/A', document_identifier: str='N/A', version: str='N/A', dataset: str='N/A', comments: str='N/A', report_name: str='statistics_report.pdf') -> None:
        """
        Creates the pdf document from stats
        
        stats (dict): descriptive and correlation statistics
        department (str): department, ground, ressource
        author (str): author(s) of document
        project_identifier (str): identifier of project
        document_identifier (str): identifier of project document_identifier
        version (str): version of document

        return: None
        """
        
        now = datetime.now()

        #report_name = "statistics_report.pdf"#f'Benchmark_report_{now.strftime("%Y-%m-%d_%H-%M-%S")}'
        doc = SimpleDocTemplate(report_name, pagesize=A4)
        page_width, page_height = A4  

        elements = []

        # Stil für die Tabelle
        styles = getSampleStyleSheet()

        heading_style = ParagraphStyle(
            "CustomStyle",
            parent=styles["Heading1"],
            fontName="Courier",  # Verwende die benutzerdefinierte Schriftart
            fontSize=18,
            textColor=colors.black,
            spaceAfter=6,
        )

        paragraph_style = ParagraphStyle(
            "CustomStyle",
            parent=styles["Normal"],
            fontName="Courier",  # Verwende die benutzerdefinierte Schriftart
            fontSize=11,
            textColor=colors.black,
            spaceAfter=0,
            alignment=TA_JUSTIFY,
        )

        table_style = TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.Color(0.9, 0.9, 0.9)),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), 'Courier'),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ])

        table_descriptive_data = [['Metric', 'X Data (Predicted)','y Data (Predicted)', 'y Data (Test)']]
        table_cross_correlation_data = [['Metric', 'Correlation','p-Value/%rms', 'Comments']]

        # Füge die Statistiken in die Tabelle ein
        table_descriptive_data.append(['Count', stats['count_X'], stats['count_pred'], stats['count_test']])
        table_descriptive_data.append(['Mean', stats['mean_X'], stats['mean_y_pred'], stats['mean_y_test']])
        table_descriptive_data.append(['Median', stats['median_X'], stats['median_y_pred'], stats['median_y_test']])
        table_descriptive_data.append(['25th Percentile', stats['percentile_25_X'], stats['percentile_25_y_pred'], stats['percentile_25_y_test']])
        table_descriptive_data.append(['50th Percentile', stats['percentile_50_X'], stats['percentile_50_y_pred'], stats['percentile_50_y_test']])
        table_descriptive_data.append(['75th Percentile', stats['percentile_75_X'], stats['percentile_75_y_pred'], stats['percentile_75_y_test']])
        table_descriptive_data.append(['Minimum', stats['min_X'], stats['min_y_pred'], stats['min_y_test']])
        table_descriptive_data.append(['Maximum', stats['max_X'], stats['max_y_pred'], stats['max_y_test']])
        table_descriptive_data.append(['Standard Deviation', stats['std_X'], stats['std_y_pred'], stats['std_y_test']])
        table_descriptive_data.append(['Kurtosis', stats['kurtosis_X'], stats['kurtosis_y_pred'], stats['kurtosis_y_test']])
        table_descriptive_data.append(['Skewness', stats['skewness_X'], stats['skewness_y_pred'], stats['skewness_y_test']])
        
        rel_rms = np.round(100*stats['rms_deviation']/stats['mean_y_test'], 1)
        table_cross_correlation_data.append(['Pearson', stats['pearson_corr'], f"{stats['pearson_null']:.3e}", 'Correlation of X and y'])
        table_cross_correlation_data.append(['Spearman', stats['spearman_corr'], f"{stats['spearman_null']:.3e}", 'Monotonicity of X and y'])
        table_cross_correlation_data.append(['RMS Deviation', stats['rms_deviation'], f'{rel_rms}%', 'RMS error of X and y'])
        
        plot_filename = "temp_plot_file.png"
        plot_image = Image(plot_filename, width=540, height=180)  # Passe die Größe des Plots nach Bedarf an

        table_descriptive = Table(table_descriptive_data, colWidths=[0.2*page_width, 0.2*page_width, 0.2*page_width, 0.2*page_width])
        table_descriptive.setStyle(table_style)

        table_cross_correlation = Table(table_cross_correlation_data, colWidths=[0.2*page_width, 0.15*page_width, 0.15*page_width, 0.3*page_width])
        table_cross_correlation.setStyle(table_style)

        # Füge die Tabelle hinzu
        elements.append(Paragraph(f'<b>Benchmark Report - {now.strftime("%Y-%m-%d")}</b>', heading_style))
        elements.append(Paragraph(f'<b>Department:</b> {department}', paragraph_style))
        elements.append(Paragraph(f'<b>Document Identifier:</b> {document_identifier} ({version})', paragraph_style))
        elements.append(Paragraph(f'<b>Author(s):</b> {author}', paragraph_style))
        elements.append(Paragraph(f'<b>Dataset:</b> {dataset}', paragraph_style))
        elements.append(Paragraph(f'<b>Comments:</b> {comments}', paragraph_style))

        elements.append(Paragraph(f'<b>Timestamp:</b> {now.strftime("%Y-%m-%d %H:%M:%S")}', paragraph_style))
        elements.append(Spacer(1,12))
        elements.append(table_descriptive)
        elements.append(Spacer(1,12))
        elements.append(plot_image)
        elements.append(Spacer(1,12))
        elements.append(table_cross_correlation)
        elements.append(Spacer(1,12))

        quality = 'Test passed successfully (correlation found)' if (stats['pearson_null']<0.05 and rel_rms<20) else 'Test failed (no correlation found)'
        null = stats['pearson_null']
        elements.append(Paragraph(f'<b>{quality}</b>', paragraph_style))
        #elements.append(Paragraph(f'<b>{quality}</b><br/>The p-value ({f"{null:.3e}"}) and relative RMS value ({rel_rms}%) was used as criteria. The p-value is a statistical measure that helps determine the strength of evidence against a null hypothesis. It represents the probability of obtaining results at least as extreme as the observed results, assuming that the null hypothesis is true.', paragraph_style))

        # Dokument speichern
        doc.build(elements)
        os.remove(plot_filename)

    def benchmark_prediction(self, X_time: np.ndarray, X_vals: np.ndarray, y_time: np.ndarray, y_vals: np.ndarray) -> None:
        """
        Integrate the embedding sectionwise
        
        X_time (np.ndarray): input timestamps
        X_vals (np.ndarray): input values
        y_time (np.ndarray): target timestamps
        y_vals (np.ndarray): target values

        return: X_vals_integrated (np.ndarray)
        """

        # Calculate prediction
        y_pred = self.segment_integration(X_times, X_vals, y_times)

        # Plot data
        self.plot_data(X_times, X_vals, y_times, y_pred, y_vals)

        # Calculate statistics
        stats = self.compute_statistics(X_vals, y_pred, y_vals)
        
        # Create and save pdf file
        self.create_pdf(stats, department=department, author=author, project_identifier=project_identifier, document_identifier=document_identifier, version=version, dataset=dataset, comments=comments, report_name=report_name)

        print("PDF created successfully")

# Define Meta data for report document

department = 'Upstream Optimization Team' # str, name of department, group or ressource
author = 'P. Booker, D. Heile, A. Danilov, C. Bouwmann' # str, name(s) of author(s)
project_identifier = 'Measurement Campaign #2' # str, name of project or topic
document_identifier = 'N/A' # str, document identifier
version = 'v1.0' # str, version of document
dataset = '\lohfile1\Groups\FlowMeter-DevTeam\Flow_Analyzer\\01_Measurements\\20242511_measurement_campaign_north_dakota (laboratory data, split 4:1 via np.random.permutation/seed=42)' # str, benchmark data set
comments = 'Benchmark of gas flow rates.' # str, description of benchmark
report_name = 'oil_flow_statistics_report.pdf' # str, name of pdf file

benchmarker = Benchmarker()
#benchmarker.benchmark_prediction(X_times, X_vals, y_times, y_vals)
