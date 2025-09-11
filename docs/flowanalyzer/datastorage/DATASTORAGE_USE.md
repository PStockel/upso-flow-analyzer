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

## Summary

The `create_data_storage` factory provides a simple, unified way to access sensor data from both local and Azure storage, making your data workflows portable and cloud-ready.
