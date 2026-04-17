# Plot correlations between set and true
# Make plotting better


import numpy as np
import pandas as pd
import os
import re
import h5py
import random
from datetime import datetime
import time
import matplotlib.pyplot as plt
from flowanalyzer.datastorage.utils import STORAGE_ENV_VAR_BY_KEY
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from flowanalyzer.constants import MPFLOOP_REFERENCE_ENCODING
from pathlib import Path

def bold(s: str) -> str:
    return f"\033[1m{s}\033[0m"
GOOD = "\U0001F7E2"
NEUTRAL = "\U0001F7E1"
BAD = "\U0001F534"

print(bold("# -------------- Dataset analysis -------------- #"))

start_time = time.time()

# Define filename and locations
mpfloop_reference_filename = "2026-04-14 10_41_10.csv"
camera_reference_filepath = r"\\lohfile1\Groups\FlowMeter-DevTeam\Flow_Analyzer\01_Measurements\measurement_campaign_2026_fpp_validation\low_gas_95_25\camera"
sensor_id = "rofm-N01-0001"
experiment_id = "rofm-N01-0001"

print(f"Filenames and locations defined - Time passed {(time.time() - start_time):.3f}s \u2714")
print(bold("# ------------- MPF loop reference ------------- #"))

# Load and show the mpfloop reference
mpfloop_base_path: str = os.getenv(STORAGE_ENV_VAR_BY_KEY["reference_storage"])
mpfloop_data_path = get_joined_path(
    mpfloop_base_path,
    ["mpfloop"],
)
mpfloop_data_storage = create_data_storage(mpfloop_data_path)
try:
    mpfloop_reference_filename = pd.read_csv(mpfloop_data_storage.get(mpfloop_reference_filename), encoding=MPFLOOP_REFERENCE_ENCODING)
    print(f"MPF loop reference loaded - Time passed {(time.time() - start_time):.3f}s \u2714")
except Exception as e:
    print(f"MPF loop reference loading failed - Time passed {(time.time() - start_time):.3f}s \u2718")
    raise e

is_nan = mpfloop_reference_filename.isna()
is_zero = (mpfloop_reference_filename)
col_has_nan   = is_nan.any(axis=0)
col_all_valid  = ~is_nan.any(axis=0)
col_all_zero  = is_zero.all(axis=0)

valid_cols = col_all_valid[col_all_valid].index.tolist()
semivalid_cols = col_has_nan[col_has_nan].index.tolist()

zero_cols = col_all_zero[col_all_zero & col_all_valid].index.tolist()
invalid_cols = mpfloop_reference_filename.columns.difference(valid_cols + zero_cols).tolist()

print(bold("Valid reference keys:"))
sucess_marker = GOOD if len(valid_cols)>0 else BAD
print(f"{len(valid_cols)} items found " + sucess_marker)

print(bold("Semi-valid reference keys:"))
sucess_marker = GOOD if len(semivalid_cols) == 0 else NEUTRAL
print(f"{len(semivalid_cols)} items found " + sucess_marker)

print(bold("Zero-valued reference keys:"))
sucess_marker = GOOD if len(zero_cols) == 0 else NEUTRAL
print(f"{len(zero_cols)} items found " + sucess_marker)

print(bold("Invalid reference keys:"))
sucess_marker = GOOD if len(invalid_cols) == 0 else BAD
print(f"{len(invalid_cols)} items found " + sucess_marker)


mpfloop_reference_filename["Time"] = pd.to_datetime(mpfloop_reference_filename["Time"])

x = mpfloop_reference_filename["Time"].to_numpy()
keys = mpfloop_reference_filename.columns[1:]   # skip "Time"

valid_keys = []
for key in keys:
    y = mpfloop_reference_filename[key].to_numpy()
    if np.isnan(y).all():
        continue
    valid_keys.append(key)

# choose subplot layout
n = len(valid_keys)
ncols = 4
nrows = int(np.ceil(n / ncols))

fig, axes = plt.subplots(
    nrows=nrows,
    ncols=ncols,
    figsize=(14, 3 * nrows),
    sharex=True,
    squeeze=False
)

axes = axes.ravel()

for ax, key in zip(axes, valid_keys):
    y = mpfloop_reference_filename[key].to_numpy()
    ax.plot(x, y)
    
    ax.set_ylabel(key, fontsize=6)
    ax.grid(True)
    ax.tick_params(axis="both", which="major", labelsize=6)

# x-label only on bottom row is usually enough
for ax_idx, ax in enumerate(axes[:len(valid_keys)]):
    if ax_idx >= (n-ncols): 
        ax.set_xlabel("Time", fontsize=6)

plt.tight_layout()
plt.savefig("mpfloop_reference.png")
plt.close()
print(f"Reference plots saved - Time passed {(time.time() - start_time):.3f}s \u2714")

print(bold("# -------------- Camera reference -------------- #"))

camera_pattern = re.compile(
    r"raw_file_(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}\.\d{3})\.hdf5"
)

files = []
timestamps = []

for fname in os.listdir(camera_reference_filepath):
    m = camera_pattern.fullmatch(fname)
    if m:
        ts_str = m.group(1)
        ts = datetime.strptime(ts_str, "%Y_%m_%d_%H_%M_%S.%f")
        files.append(fname)
        timestamps.append(ts)

files_ts = sorted(zip(files, timestamps), key=lambda x: x[1])
files, timestamps = zip(*files_ts) if files_ts else ([], [])

path = Path(*[camera_reference_filepath,"info.txt"])  # your file
print(bold("General:"))
print(f"Camera files loaded - Time passed {(time.time() - start_time):.3f}s \u2714")
print(f"Number of camera files: {len(files)}")
print("Start timestamp: ", timestamps[0])
print("End timestamp: ", timestamps[-1])

rows = []
with path.open("r", encoding="utf-8") as f:
    for line in f:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        rows.append((key.strip(), value.strip()))

print(bold("Frameshape:"))
for key, value in rows[1:5]:
    print(f"{key}: {value}")

print(bold("Acquisition:"))
for key, value in rows[5:7]:
    print(f"{key}: {value}")

print(bold("Processing:"))
for key, value in rows[8:13]:
    print(f"{key}: {value}")

print(bold("System:"))
for key, value in rows[13:18]:
    print(f"{key}: {value}")

x = np.diff(np.array(timestamps, dtype="datetime64[ms]"))
print(bold("Burst statistics:"))
print("Minimum time delay:", np.min(x))
print("Mean time delay:", np.mean(x))
print("Maximum time:", np.max(x))
x = x / np.timedelta64(1, "s")
if np.std(x) / np.mean(x) <= 0.01:
    print(f"\u2794  STD of timing lower than 1% of mean " + GOOD)
else:
    print(f"\u2794  STD of timing higher than 1% of mean " + BAD)


plt.figure()
plt.hist(x, bins=50)
plt.xlabel("Time delta of camera files [s]")
plt.ylabel("Count [#]")
plt.grid(True)

example_files = random.sample(files, 5)

strips = []
labels = []

for fname in example_files:
    path = os.path.join(camera_reference_filepath, fname)
    with h5py.File(path, "r") as h5:
        arr = h5["Raw image data"][()]

    if arr.ndim != 3:
        print(f"{fname}: unexpected shape {arr.shape}, skipping")
        continue

    if arr.shape[0] <= arr.shape[-1]:
        frames = arr
    else:
        frames = np.moveaxis(arr, -1, 0)

    strip = np.concatenate([frames[i] for i in range(frames.shape[0])], axis=1)

    strips.append(strip)
    labels.append(fname)

if strips:
    fig, axes = plt.subplots(
        nrows=len(strips),
        ncols=1,
        figsize=(20, 1.2 * len(strips)),
        squeeze=False
    )

    axes = axes[:, 0]

    for ax, strip, label in zip(axes, strips, labels):
        ax.imshow(strip, cmap="gray", aspect="auto")
        ax.axis("off")

        ax.text(
            0.01, 0.95, label,
            transform=ax.transAxes,
            color="white",
            fontsize=10,
            ha="left",
            va="top",
            bbox=dict(facecolor="black", alpha=0.35, pad=2, edgecolor="none")
        )

    fig.subplots_adjust(
        left=0,
        right=1,
        bottom=0,
        top=1,
        hspace=0,
        wspace=0
    )

plt.savefig("camera_reference.png")
plt.close()
print(f"Camera images saved - Time passed {(time.time() - start_time):.3f}s \u2714")

print(bold("# ----------------- Sensor data ---------------- #"))
sensor_base_path: str = os.getenv(STORAGE_ENV_VAR_BY_KEY["emat_input_storage"])
sensor_data_path = get_joined_path(
    sensor_base_path,
    [sensor_id, experiment_id],
)
sensor_data_storage = create_data_storage(sensor_data_path)