OVERVIEW
========
This directory contains feature selection and analysis algorithms for multiphase flow measurements.
Two dimensionality reduction approaches are implemented: Gram-Schmidt orthogonalization and PCA.
Both methods reduce high-dimensional embeddings to optimal feature sets that maximize correlation 
with separator flow measurements (Gas, Oil, Water phases).

The pipeline integrates flowmeter embeddings over separator measurement intervals and applies 
feature selection to create compact representations suitable for flow prediction.

ALGORITHMS
==========

Gram-Schmidt Feature Selection:
--------------------------------
- Iteratively selects features with highest correlation to target flow values
- Applies orthogonalization to remove redundancy between selected features  
- Creates orthogonal basis vectors through L2 normalization
- Trained on training set, then applies learned transformation to test/validation sets
- Preserves feature independence while maximizing flow prediction capability
- Number of components controlled by N_GS_COMPONENTS in config.py

PCA Feature Reduction:
----------------------
- Applies Principal Component Analysis for dimensionality reduction
- Transforms features to uncorrelated principal components
- Captures maximum variance in minimal dimensions
- Number of components controlled by N_PCA_COMPONENTS in config.py

Time Shift Optimization:
------------------------
- Grid search over time offsets between flowmeter and separator measurements
- Identifies optimal temporal alignment that maximizes feature-flow correlation
- Accounts for sensor lag and data processing delays

CORE FILES
==========
config.py - Configuration parameters for all scripts:
    - Separator measurement interval thresholds
    - Time correction values for each phase
    - Feature selection parameters (N_GS_COMPONENTS, N_PCA_COMPONENTS)
    - Time shift search configuration

utils_common.py - Shared utility functions:
    - Data loading (embeddings and flow data)
    - Flow data pairing (liquid and ratio calculation)
    - Embedding integration over measurement intervals
    - Statistical calculations and visualization helpers

FEATURE SELECTION SCRIPTS
==========================
feature_selection_GS_GLR.py - Gram-Schmidt selection for Gas/Liquid/Ratio flows
    - Pairs oil and water to compute liquid and ratio
    - Applies Gram-Schmidt orthogonalization independently for each flow type
    - Saves transformation models and reduced features
    - Generates t-SNE visualizations comparing original vs selected features

feature_selection_GS_GOW.py - Gram-Schmidt selection for Gas/Oil/Water flows
    - Processes each phase independently
    - Applies Gram-Schmidt orthogonalization for each flow type
    - Saves transformation models and reduced features
    - Generates t-SNE visualizations

feature_selection_PCA_GLR.py - PCA reduction for Gas/Liquid/Ratio flows
    - Pairs oil and water to compute liquid and ratio
    - Applies PCA independently for each flow type
    - Saves PCA models and reduced features
    - Visualizes explained variance and feature-flow correlations

feature_selection_PCA_GOW.py - PCA reduction for Gas/Oil/Water flows
    - Processes each phase independently
    - Applies PCA for each flow type
    - Saves PCA models and reduced features
    - Visualizes explained variance and feature-flow correlations

ANALYSIS SCRIPTS
================
meas_intervals_flowmeter.py - Analyzes flowmeter (embedding) measurement intervals
    - Calculates time intervals between consecutive measurements
    - Generates histograms for train/test/combined datasets
    - Identifies outliers and statistical patterns
    Output: flowmeter_measurement_intervals_histograms.png

meas_intervals_separator.py - Analyzes separator measurement intervals for all phases
    - Calculates time intervals between consecutive flow measurements
    - Generates histograms for each phase (gas/oil/water) and combined
    - Shows both filtered and unfiltered data
    Output: separator_measurement_intervals_*.png (3 files)

time_shift.py - Correlation-based time shift optimization
    - Performs grid search over time shifts
    - Calculates correlation between features and flows at each shift
    - Plots correlation profiles to identify optimal alignment
    - Uses top N features (from config.N_TOP_FEATURES_FOR_TIME_SHIFT)
    Output: Time shift correlation plots

tSNE_original_whole_embeddings_dataset.py - t-SNE visualization of original embeddings
    - Projects complete dataset (train + test) to 2D using t-SNE
    - Visualizes train/test split, time evolution, and flow patterns
    - Creates 5 subplots colored by different attributes
    Output: tSNE_original_embeddings_wholeset.png

CONFIGURATION
=============
All scripts read configuration from config.py. Key parameters:

Measurement Filtering:
- SEPARATOR_SAMPLING_INTERVAL_MIN/MAX: Valid separator interval range (seconds)
- FLOW_INTERVAL_MIN/MAX: Valid flowmeter interval range (seconds)

Time Alignment:
- SEPARATOR_TIME_CORRECTION_GAS/OIL/WATER: Phase-specific time corrections (seconds)
- TIME_SHIFT_SEARCH_MIN/MAX/STEP: Grid search parameters for time shift optimization

Feature Selection:
- N_GS_COMPONENTS: Number of Gram-Schmidt orthogonal features (default: 10)
- N_PCA_COMPONENTS: Number of PCA principal components (default: 10)
- N_TOP_FEATURES_FOR_TIME_SHIFT: Features used for time shift search (default: 3)

USAGE WORKFLOW
==============
1. Configure parameters in config.py
2. Run measurement interval analysis to understand data quality:
   - python meas_intervals_flowmeter.py
   - python meas_intervals_separator.py
3. Run time shift analysis to find optimal alignment:
   - python time_shift.py
4. Apply feature selection:
   - python feature_selection_GS_GLR.py  (or other variants)
   - python feature_selection_PCA_GLR.py  (or other variants)
5. Visualize original embeddings:
   - python tSNE_original_whole_embeddings_dataset.py

OUTPUT FILES
============
The scripts generate:
- PNG plots for visualization
- NPZ files with reduced features (e.g., gs_features_gas.npz)
- PKL files with transformation models (e.g., gs_transform_gas.pkl)



