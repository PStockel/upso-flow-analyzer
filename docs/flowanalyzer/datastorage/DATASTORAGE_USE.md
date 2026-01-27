# Data Access with the DataStorage Factory

This project provides a unified interface for accessing sensor data from different storage backends, such as the local filesystem and Azure Blob Storage. The core entry point is the `create_data_storage` factory function, which automatically selects the appropriate storage implementation based on the path you provide.

## Features

- **Unified API** for local and Azure Blob Storage.
- **Automatic backend selection** based on path prefix.
- **Recursive and non-recursive directory listing.**
- **Seamless integration** with HDF5 sensor data workflows and the `Hdf5FileDataRecord` class.

______________________________________________________________________

## Environment Requirements

For use with Azure, you are required to set the environment variable `AZURE_STORAGE_ACCOUNT_NAME`. To persist this variable, create a `.env` file with the following content:

```
AZURE_STORAGE_ACCOUNT_NAME="your_account_name"
```

## Usage

### 1. Import the Factory

```python
from flowanalyzer.datastorage.datastoragefactory import create_data_storage
```

### 2. Create a DataStorage Instance

By using the `create_data_storage` method, the correct DataStorage is created based on the prefix used in the given path. Currently supported paths are:

| Prefix       | Backend            | Example Usage                                                               |
| ------------ | ------------------ | --------------------------------------------------------------------------- |
| `file:`      | Local filesystem   | `file:C:/data/myfile.hdf5`                                                  |
| `file://`    | Local filesystem   | `file:///data/myfile.hdf5`                                                  |
| (no prefix)  | Local filesystem   | `./data/myfile.hdf5`                                                        |
| `az://`      | Azure Blob Storage | `az://container/path/to/blob`                                               |
| `azureml://` | AzureML Datastore  | `azureml://.../datastores/container/paths/blob`                             |
| `wasbs://`   | AzureML Datastore  | `wasbs://<container_name>@<account-name>.blob.core.windows.net/<blob-path>` |

______________________________________________________________________

#### Local Filesystem

You can use either a plain path or a `file://` prefix:

```python
# Using a plain path
data_storage = create_data_storage("./data")

# Using a file:// prefix
data_storage = create_data_storage("file://./data")
```

#### Azure Blob Storage

You can use an Azure-style URL:

```python
# Using az://<container>/<blob_path>
data_storage = create_data_storage("az://my-container/path/to/data")
```

Or an AzureML-style URL:

```python
data_storage = create_data_storage(
    "azureml://subscriptions/<sub_id>/resourcegroups/<rg>/workspaces/<ws>/datastores/<container>/paths/<blob_path>"
)
```

> **Note:**\
> For Azure access, set the environment variable `AZURE_STORAGE_ACCOUNT_NAME` before running your code.

______________________________________________________________________

### 3. List Files

```python
# List all files recursively in the storage
files = data_storage.ls(recursive=True)
print(files)
```

______________________________________________________________________

### 4. Read a File

```python
import h5py

# Get a file as a binary stream
with data_storage.get("myfile.hdf5") as binary_file:
    # Use h5py or other libraries to read the file
    with h5py.File(binary_file, "r") as h5file:
        print(h5file.keys())
```

______________________________________________________________________

### 5. Put file to storage

```python
import h5py

with data_storage.open_write_stream('myfile') as binary_file:
    with h5py.File(binary_file, 'r') as h5file:
        # Your file operations

```

______________________________________________________________________

### 6. Example for Low-Level HDF5 Access (Direct Operation on the HDF5 File)

#### Example: Local File

```python
from flowanalyzer.datastorage.datastoragefactory import create_data_storage
from pathlib import Path
import h5py

# Local file access
sensor_data_path = Path("./local_path/to/dir/holding/my_hdf5.hdf5")
data_storage = create_data_storage(str(sensor_data_path.parent))
with data_storage.get(sensor_data_path.name) as binary_file:
    with h5py.File(binary_file, "r") as h5file:
        print(h5file.keys())
```

#### Example: Azure Blob Storage

```python
from flowanalyzer.datastorage.datastoragefactory import create_data_storage
import h5py

# Azure Blob Storage access
data_storage = create_data_storage("az://container/my_hdf5_blobs")
azure_log_files = [
    file_path for file_path in data_storage.ls(recursive=True) if file_path.endswith(".hdf5")
]
with data_storage.get(azure_log_files[0]) as binary_file:
    with h5py.File(binary_file, "r") as h5file:
        print(h5file.keys())
```

______________________________________________________________________

### 7. Using `Hdf5FileDataRecord` for High-Level Log-File Access

The `Hdf5FileDataRecord` class (from `datalogging_v2.hdf5_multi_file_record`) provides a high-level interface for reading and iterating over state data in HDF5 log files from the flowmeter.\
You can use it directly with file-like objects returned by the storage factory.

#### Example: Local File

```python
from flowanalyzer.datastorage.datastoragefactory import create_data_storage
from datalogging_v2.hdf5_multi_file_record import Hdf5FileDataRecord
from common.data_types.state_data import StateDataKey
from common.waveform import WaveformDataType, WaveformSensorId

data_storage = create_data_storage("./data")
my_h5files = [
    file_path for file_path in data_storage.ls(recursive=True) if file_path.endswith(".hdf5")
]

with data_storage.get(my_h5files[0]) as binary_file:
    with Hdf5FileDataRecord.reader(binary_file) as log_reader:
        configs = log_reader.config  # Provides measurement configuration
        for state_data_raw in log_reader.iter_state_data():
            specific_key = StateDataKey(
                timeslot_nr=1,
                sensor_id=WaveformSensorId.SENSOR_A,
                data_type=WaveformDataType.COMPLEX_IQ_FORWARD,
            )
            specific_iq_data = state_data_raw.get_data(specific_key)
            print(f"{specific_iq_data.shape = }")
```

#### Example: Azure Blob Storage

```python
from flowanalyzer.datastorage.datastoragefactory import create_data_storage
from datalogging_v2.hdf5_multi_file_record import Hdf5FileDataRecord
from common.data_types.state_data import StateDataKey
from common.waveform import WaveformDataType, WaveformSensorId

data_storage = create_data_storage("az://container/path/to/data")
azure_log_files = [
    file_path for file_path in data_storage.ls(recursive=True) if file_path.endswith(".hdf5")
]

with data_storage.get(azure_log_files[0]) as binary_file:
    with Hdf5FileDataRecord.reader(binary_file) as log_reader:
        print(f"Number of state data: {log_reader.get_nr_of_state_data()}")
        for state_data_raw in log_reader.iter_state_data():
            specific_key = StateDataKey(
                timeslot_nr=1,
                sensor_id=WaveformSensorId.SENSOR_A,
                data_type=WaveformDataType.COMPLEX_IQ_FORWARD,
            )
            specific_iq_data = state_data_raw.get_data(specific_key)
            print(f"{specific_iq_data.shape = }")
```

______________________________________________________________________

## Advanced: Integration with HDF5 Readers

You can pass the file-like object returned by `.get()` directly to `h5py.File` or other readers, enabling seamless data access regardless of the storage backend.

______________________________________________________________________

## Working with Delta Tables

The DataStorage interface provides dedicated methods for reading and writing Delta Lake tables, which offer ACID transactions, schema evolution, and time travel capabilities. These methods are particularly useful for managing structured sensor data and analysis results.

### Reading Delta Tables

Use the `read_delta()` method to read Delta tables into Polars DataFrames:

```python
from flowanalyzer.datastorage.datastoragefactory import create_data_storage

# Azure Blob Storage
data_storage = create_data_storage("az://my-container/delta-tables")
df = data_storage.read_delta("sensor_measurements")
print(df.head())
```

The method automatically handles:

- **Authentication** via the configured Azure credentials
- **Storage options** for Azure Blob Storage access
- **Schema inference** from the Delta table metadata

______________________________________________________________________

### Writing Delta Tables

The `write_delta()` method supports two modes of operation:

#### 1. Initial Table Creation

When writing to a path that doesn't contain a Delta table, a new table is created:

```python
import polars as pl
from flowanalyzer.datastorage.datastoragefactory import create_data_storage

# Create sample data
df = pl.DataFrame(
    {
        "sensor_id": ["sensor_a", "sensor_b", "sensor_c"],
        "timestamp": [1000, 2000, 3000],
        "value": [1.5, 2.3, 1.8],
    }
)

# Write as a new Delta table
data_storage = create_data_storage("az://my-container/delta-tables")
data_storage.write_delta(
    path="sensor_measurements",
    data=df,
    partition_cols=["sensor_id"],  # Optional partitioning
)
```

#### 2. Merge (Upsert) Operations

When writing to an existing Delta table, the method automatically performs a **merge (upsert)** operation:

```python
# New data to merge
new_df = pl.DataFrame(
    {
        "sensor_id": ["sensor_a", "sensor_d"],
        "timestamp": [1000, 4000],  # sensor_a timestamp matches existing record
        "value": [2.1, 3.2],  # Updated value for sensor_a, new record for sensor_d
    }
)

# Merge into existing table
data_storage.write_delta(
    path="sensor_measurements",
    data=new_df,
    delta_merge_options={
        "predicate": "source.sensor_id = target.sensor_id AND source.timestamp = target.timestamp"
    },
)
```

The merge operation:

- **Updates existing records** when the merge predicate matches
- **Inserts new records** when no match is found
- Implements **upsert behavior** (update + insert)

______________________________________________________________________

### Merge Keys and Predicates

The `delta_merge_options` parameter accepts a dictionary with merge configuration:

```python
delta_merge_options = {
    "predicate": "source.sensor_id = target.sensor_id AND source.timestamp = target.timestamp"
}
```

The **predicate** defines the matching condition:

- `source` refers to the incoming DataFrame
- `target` refers to the existing Delta table
- Multiple columns can be combined using `AND`/`OR` operators

**Example: Single Key Match**

```python
delta_merge_options = {"predicate": "source.id = target.id"}
```

**Example: Composite Key Match**

```python
delta_merge_options = {
    "predicate": "source.sensor_id = target.sensor_id AND source.date = target.date"
}
```

______________________________________________________________________

### Schema Evolution

Enable schema evolution to allow adding new columns during merge operations:

```python
# Original table has columns: sensor_id, timestamp, value

# New data with additional column
df_with_new_col = pl.DataFrame(
    {
        "sensor_id": ["sensor_a"],
        "timestamp": [1000],
        "value": [2.5],
        "quality": ["good"],  # New column
    }
)

# Write with schema evolution enabled
data_storage.write_delta(
    path="sensor_measurements",
    data=df_with_new_col,
    delta_merge_options={
        "predicate": "source.sensor_id = target.sensor_id AND source.timestamp = target.timestamp"
    },
    allow_schema_evolution=True,
)
```

> **Note:** When `allow_schema_evolution=True`, you must provide `delta_merge_options`.

______________________________________________________________________

### Complete Example: Incremental Data Loading

```python
import polars as pl
from flowanalyzer.datastorage.datastoragefactory import create_data_storage
import logging

# Initialize storage
data_storage = create_data_storage("az://my-container/delta-tables")
logger = logging.getLogger(__name__)

# Initial batch of sensor data
initial_data = pl.DataFrame(
    {
        "sensor_id": ["sensor_a", "sensor_b", "sensor_c"],
        "date": ["2026-01-01", "2026-01-01", "2026-01-01"],
        "timestamp": [1000, 1000, 1000],
        "temperature": [20.5, 21.3, 19.8],
        "pressure": [1013.2, 1012.8, 1014.1],
    }
)

# Create initial table with partitioning
data_storage.write_delta(
    path="sensor_readings", data=initial_data, partition_cols=["date"], logger=logger
)

# Subsequent incremental updates
new_readings = pl.DataFrame(
    {
        "sensor_id": ["sensor_a", "sensor_d"],
        "date": ["2026-01-01", "2026-01-02"],
        "timestamp": [1000, 2000],
        "temperature": [20.8, 22.1],  # Updated value for sensor_a
        "pressure": [1013.5, 1011.9],
    }
)

# Merge new data (updates sensor_a, inserts sensor_d)
data_storage.write_delta(
    path="sensor_readings",
    data=new_readings,
    delta_merge_options={
        "predicate": "source.sensor_id = target.sensor_id AND source.date = target.date"
    },
    logger=logger,
)

# Read the updated table
result = data_storage.read_delta("sensor_readings")
print(result)
```

______________________________________________________________________

## Summary

The `create_data_storage` factory provides a simple, unified way to access sensor data from both local and Azure storage, making your data workflows portable and cloud-ready. With built-in Delta Lake support, you can efficiently manage structured data with ACID guarantees, schema evolution, and automatic upsert capabilities.
