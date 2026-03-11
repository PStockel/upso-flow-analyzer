"""Helper classes and mocks for fingerprint unit tests."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch

from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.fingerprint.core.normalization import BscanNormalizationParams
from flowanalyzer.model.fingerprint.ematresnetautoencoder import EmatResNetAutoEncoder

# ---------------- HDF5 Mock Helpers (extracted to reduce fixture complexity) ---------------- #


class MockDataset:
    """Lightweight stand-in for a 3D measurement dataset."""

    def __init__(self, n_measurements, num_ascans, ascan_len_raw, timestamp):
        # Create data with variance across measurements and ascans to ensure non-zero std
        base = np.arange(ascan_len_raw, dtype=">i2")[None, None, :]
        ascans = np.arange(num_ascans, dtype=">i2")[None, :, None]
        meas = np.arange(n_measurements, dtype=">i2")[:, None, None]
        # Scale the synthetic signal to robustly increase std across axes,
        # avoiding pooled-std edge cases when combining with initial defaults.
        scale = np.int16(100)
        data = (base * scale) + (ascans * scale) + (meas * scale)
        self._data = data
        self.attrs = {"timestamp": timestamp}
        self.shape = data.shape
        self.dtype = data.dtype

    def __getitem__(self, item):  # mimic h5py dataset semantics
        return self._data if item == () else self._data[item]


class MockValueDataset:
    """Scalar/value style dataset accessed via [()]."""

    def __init__(self, value_bytes: bytes):
        self._value = value_bytes
        self.attrs = {}

    def __getitem__(self, item):
        if item == ():
            return self._value
        raise KeyError(item)


class MockHDF5Context:
    """Context manager simulating an EMAT sensor HDF5 file structure."""

    def __init__(
        self,
        n_measurements: int = 44,
        num_ascans: int = 8,
        ascan_len_raw: int = 64,
        timeslot_durations: tuple[float, float] = (1.0, 2.0),
    ):
        mpf_config = {
            "StateList": [{"TimeslotList": [{"Duration": d} for d in timeslot_durations]}]
        }
        mpf_bytes = json.dumps(mpf_config).encode("utf-8")

        self.meta = {
            "config": {
                "data_recorder": MockValueDataset(b"recorder_config"),
                "measurement_profile": MockValueDataset(b"profile_config"),
                "mpf_measurement": MockValueDataset(mpf_bytes),
            },
            "states": {
                "state_000": {
                    "active_sensors": MockValueDataset(b"sensor_config"),
                    "sensor_name_mapping": MockValueDataset(b"sensor_map"),
                }
            },
        }
        self.reference_data = MockValueDataset(b"reference_placeholder")
        self.state_data = {
            f"superloop_{i:05d}_state_000": MockDataset(
                n_measurements, num_ascans, ascan_len_raw, float(i)
            )
            for i in range(500, 510)
        }
        self._root = {
            "meta": self.meta,
            "reference_data": self.reference_data,
            "state_data": self.state_data,
        }

    def __enter__(self):  # pragma: no cover - simple resource pattern
        return self._root

    def __exit__(self, exc_type, exc, tb):  # pragma: no cover
        return False


class MockSensorFile(EmatSensorDataFile):
    """Sensor file wrapper providing open_hdf5 interface."""

    def __init__(self, filepath: Path):
        storage = MagicMock()
        storage.load.return_value = b""
        storage.save.return_value = None
        super().__init__(filepath=filepath, storage=storage, config_type="dummy")

    def open_hdf5(self):  # pragma: no cover
        return MockHDF5Context()


# ---------------- Dummy Model ---------------- #


class DummyModel(EmatResNetAutoEncoder):
    """Minimal dummy model for fingerprint asset unit tests."""

    def __init__(self, *args, **kwargs):
        """Initialize the dummy model used in unit tests.

        Notes
        -----
        Normalization strategy: In the production pipeline, B-scans are normalized as
        ``(bscan - mean) / maximum`` (or by standard deviation depending on the metric).
        For this dummy model we set ``mean = 0`` and ``maximum = 1`` to make the
        normalization effectively a no-op, while ensuring the divisor (``maximum``)
        is never zero. This avoids divide-by-zero and keeps tests focused on asset
        wiring and logging behavior rather than numeric stability.
        """
        super().__init__(*args, **kwargs)
        self._initialize_model()
        # Provide required metadata so inference asset can access without None errors
        self.emat_loading = {
            "measurements_to_load": [
                "04F_04F_00",
                "03F_03F_00",
                "02F_02F_00",
                "01F_01F_00",
                "00F_00F_00",
            ]
        }
        self.cleaning = {"interpolate": True, "interpolation_type": "nearest"}
        self.sampling = {
            "ascan_start": 5,
            "ascan_stop": 108,
            "a_scan_stride": 4,
            "num_of_partitions": 2,
        }
        self.normalization_parameters = BscanNormalizationParams(
            mean=np.zeros((1, 1)), maximum=np.ones((1, 1))
        )

    def _initialize_model(self, **kwargs):  # pragma: no cover - minimal stub
        class _Stub:
            device = "cpu"

            def __call__(self, x):
                return x

            def eval(self):
                return None

            def log_model(self, *_, **__):  # compatibility hook
                return None

        self.encoder = _Stub()
        self.decoder = _Stub()

    def train(self, *_, **__):  # pragma: no cover
        return None

    def get_bscan_embedding(self, bscan, *_, **__):  # pragma: no cover
        return Embedding(
            embedding_data=np.zeros((4,), dtype=float),
            timestamp=bscan.timestamp,
            source_file=bscan.source_file,
        )

    def get_channeled_bscan(self, bscan):  # satisfy abstract method
        return bscan

    def _calculate_loss_dict(self, data_loader, *_, **__):  # pragma: no cover
        """Return a static loss dict to satisfy abstract interface."""
        return {"reconstruction_loss": 0.0}

    @staticmethod
    def collate_bscans(batch):  # pragma: no cover
        """Minimal collate producing tensor & timestamps for a batch of BScans."""
        if not batch:
            return {"tensor": torch.zeros((0, 1, 1, 1)), "timestamps": np.zeros((0,))}
        tensor = torch.zeros((len(batch), 1, 1, 1))
        timestamps = np.array([getattr(b, "timestamp", 0.0) for b in batch], dtype=float)
        return {"tensor": tensor, "timestamps": timestamps}

    @staticmethod
    def compose_bscans_to_tensor(batch):  # pragma: no cover
        batch_size = len(batch)
        tensor = torch.zeros((batch_size, 1, 1, 1))
        timestamps = np.zeros(batch_size, dtype=float)
        return tensor, timestamps


# ---------------- Mock Bscan ---------------- #
class MockBscan:
    def __init__(self, timestamp: float, source_file):
        self.timestamp = timestamp
        self.source_file = source_file
        self.scan_data = np.zeros((1, 1), dtype=float)
        self.ascan_sampling_time = 0.0
        self.measurement_names = []
