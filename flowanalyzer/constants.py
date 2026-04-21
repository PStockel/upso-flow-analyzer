"""Constants for the flow analyzer."""

# Maximum embedding dimension for the auto-calibration. This is used to limit the size of the
# embedding vectors that are used in the auto-calibration model.
MAX_EMBEDDING_DIMENSION = 10000

MPFLOOP_REFERENCE_ENCODING = "cp1252"

SECONDS_IN_HOUR = 3600
SECONDS_IN_DAY = 24 * SECONDS_IN_HOUR

MIN_RATE_ACCURACY_PER_PHASE = {
    "oil": 0.05,  # m3/h
    "gas": 50,  # m3/h
    "liquid": 0.05,  # m3/h
    "water": 0.05,  # m3/h
}
MIN_SAMPLES = 2
MIN_DENSITY_THRESHOLD_PER_PHASE = {
    phase: MIN_SAMPLES / min_rate for phase, min_rate in MIN_RATE_ACCURACY_PER_PHASE.items()
}  # Minimum density threshold for each phase in training
