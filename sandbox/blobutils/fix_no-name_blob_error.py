"""
This script relocates blobs in an Azure Blob Storage container by moving job history files from a
buggy directory structure to a corrected one. Specifically, it moves files from the
`<sensor>/<no-name>/<experiment_id>/<2-digit>_job/_job_history/...` structure to
`<sensor>/<experiment_id>/<2-digit>_job/_job_history/...`.
This error occurs, for example, when two backslashes is mistakenly included in the path,
e.g. `rofm-n01-0003//exp1/60_job/_job_history/...` instead of
`rofm-n01-0003/exp1/60_job/_job_history/...`.

To run this script, ensure you selected the correct storage account by setting the
`STORAGE_ACCOUNT_NAME` variable. You can toggle `DRY_RUN` to simulate the
relocation without making actual changes.
The script cleans all sensor folders found at the top level of the given container, e.g.
`results/rofm-n01-0003/`, `results/rofm-n01-0004/`, etc.
"""

import re
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

# --- Configuration ---
DRY_RUN = False
STORAGE_ACCOUNT_NAME = "stflowanalyzerprodnorthe"
# STORAGE_ACCOUNT_NAME = "stflowanalyzerdevnortheu"
CONTAINER_NAME = "results"
ACCOUNT_URL = f"https://{STORAGE_ACCOUNT_NAME}.blob.core.windows.net"

# Regex to validate sensor IDs at the top level
SENSOR_PATTERN = re.compile(r"^rofm-n01-\d{4}/$")
# Regex to ensure we only move files inside the 2-digit job folders
JOB_HISTORY_PATTERN = re.compile(r"^([^/]+)/(\d{2}_.+/_job_history/*/.*)$")


def relocate_optimized():
    if not STORAGE_ACCOUNT_NAME:
        print("Error: STORAGE_ACCOUNT_NAME is not configured. Please set it in this script.")
        return

    credential = DefaultAzureCredential()
    service_client = BlobServiceClient(account_url=ACCOUNT_URL, credential=credential)
    container_client = service_client.get_container_client(CONTAINER_NAME)

    print(f"--- Optimized Search ({'DRY RUN' if DRY_RUN else 'LIVE'}) ---")

    # 1. List only the "folders" at the root level (results/)
    # walk_blobs with delimiter='/' acts like a directory listing
    top_level_folders = container_client.walk_blobs(name_starts_with=None, delimiter='/')

    moved_count = 0

    for folder in top_level_folders:
        # Check if this folder is a sensor folder (e.g., 'rofm-n01-0003/')
        if SENSOR_PATTERN.match(folder.name):
            sensor_path = folder.name  # includes the trailing slash
            bug_path_prefix = f"{sensor_path}/"

            # 2. Check if the <no-name> folder exists inside this sensor
            # We list blobs with this specific prefix
            bugged_blobs = container_client.list_blobs(name_starts_with=bug_path_prefix)

            for blob in bugged_blobs:
                # blob.name looks like: rofm-n01-0003/<no-name>/exp1/60_job/_jobhistory/file.txt
                # We strip the 'sensor/<no-name>/' part to parse the rest
                relative_path = blob.name.replace(bug_path_prefix, "")

                match = JOB_HISTORY_PATTERN.match(relative_path)
                if match:
                    experiment_id = match.group(1)
                    remaining_path = match.group(2)

                    # Target: sensor/experiment/job/_jobhistory/...
                    new_name = f"{sensor_path}{experiment_id}/{remaining_path}"

                    process_move(container_client, blob.name, new_name)
                    moved_count += 1

    print(f"\n--- Process Finished ---")
    print(f"Total blobs handled: {moved_count}")


def process_move(container_client, old_name, new_name):
    if DRY_RUN:
        print(f"[DRY RUN] Move: {old_name} -> {new_name}")
    else:
        source_blob_url = f"{container_client.url}/{old_name}"
        new_blob_client = container_client.get_blob_client(new_name)

        # Start server-side copy
        new_blob_client.start_copy_from_url(source_blob_url)

        # Verify and delete
        if new_blob_client.get_blob_properties():
            container_client.delete_blob(old_name)
            print(f"[LIVE] Moved: {old_name}")


if __name__ == "__main__":
    relocate_optimized()
