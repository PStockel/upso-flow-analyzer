"""
Configuration Parameters for Multiphase Flow Analysis

This module defines all configuration parameters for:
- Separator measurement filtering
- Time alignment corrections
- Feature selection algorithms
- Data quality thresholds
"""

# ============================================================================
# Separator Measurement Interval Filtering
# ============================================================================
# Valid range for separator measurement intervals (in seconds)
# Measurements with intervals outside this range are considered outliers
# and will be excluded from analysis
SEPARATOR_SAMPLING_INTERVAL_MIN = 750.0  # seconds (12.5 minutes)
SEPARATOR_SAMPLING_INTERVAL_MAX = 1100.0  # seconds (18.3 minutes)

# ============================================================================
# Separator Time Correction
# ============================================================================
# Time correction to align separator timestamps with flowmeter timestamps (in seconds)
# These corrections account for sensor lag and data processing delays
SEPARATOR_TIME_CORRECTION_GAS = 230.0  # seconds
SEPARATOR_TIME_CORRECTION_OIL = 230.0  # seconds
SEPARATOR_TIME_CORRECTION_WATER = 230.0  # seconds

# ============================================================================
# Time Shift Search Configuration
# ============================================================================
# Number of top features to use for time shift optimization
# The algorithm will find optimal time shifts for the N best-correlating features
N_TOP_FEATURES_FOR_TIME_SHIFT = 3

# Time shift search range (in seconds)
# Defines the grid search space for finding optimal time alignment
TIME_SHIFT_SEARCH_MIN = -1200  # seconds (-20 minutes)
TIME_SHIFT_SEARCH_MAX = 1200   # seconds (+20 minutes)
TIME_SHIFT_SEARCH_STEP = 10    # seconds (search granularity)

# ============================================================================
# Flowmeter Data Filtering
# ============================================================================
# Valid range for flowmeter measurement intervals (in seconds)
# Used to filter out measurement anomalies
FLOW_INTERVAL_MIN = 780.0   # seconds (13 minutes)
FLOW_INTERVAL_MAX = 1100.0  # seconds (18.3 minutes)

# ============================================================================
# Feature Selection Configuration
# ============================================================================
# Number of features/components to select for dimensionality reduction

# For Gram-Schmidt orthogonalization-based feature selection
N_GS_COMPONENTS = 10  # Number of orthogonal features to select

# For PCA-based dimensionality reduction
N_PCA_COMPONENTS = 10  # Number of principal components to retain

# Note: Both methods reduce from high-dimensional embeddings to N_COMPONENTS features