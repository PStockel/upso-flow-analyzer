"""Bscan dataset and collation functions."""

import random
from logging import Logger

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from flowanalyzer.data.sensor.bscan import BScan, load_cleaned_bscans_from_file
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datasets.ops.datasetmetadata import DatasetMetadata
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder


class BScanInfo:
    """Class representing metadata information of a BScan in the EMAT sensor data."""

    file: EmatSensorDataFile
    index: int


def get_all_bscans_of_files(emat_sensor_files: list[EmatSensorDataFile]) -> list[BScanInfo]:
    """Get all BScans from a list of EMAT sensor data files.

    Args:
        emat_sensor_files: List of EMAT sensor data files.

    Returns:
        List of BScanInfo objects representing all BScans in the files.
    """
    bscan_list = []
    for sensor_file in emat_sensor_files:
        num_bscans = sensor_file.get_bscan_count()
        for bscan_index in range(num_bscans):
            bscan_info = BScanInfo()
            bscan_info.file = sensor_file
            bscan_info.index = bscan_index
            bscan_list.append(bscan_info)
    return bscan_list


class BscanDataset(Dataset):
    """Dataset for BScans loaded from EMAT sensor data files."""

    dataset_metadata: DatasetMetadata
    bscan_list: list[BScanInfo]
    shuffle: bool
    measurements_to_load: list[str]

    def __init__(
        self,
        dataset_metadata: DatasetMetadata,
        files: list[EmatSensorDataFile],
        measurements_to_load: list[str],
        shuffle: bool = False,
    ):
        """Initialize the BscanDataset."""
        self.dataset_metadata = dataset_metadata
        self.bscan_list = get_all_bscans_of_files(emat_sensor_files=files)
        self.shuffle = shuffle
        if self.shuffle:
            random.shuffle(self.bscan_list)
        self.measurements_to_load = measurements_to_load

    def __getitem__(self, idx):
        """Return BScans from the dataset."""
        bscan_info = self.bscan_list[idx]
        loaded_bscan = load_cleaned_bscans_from_file(
            sensor_file=bscan_info.file,
            measurements_to_load=self.measurements_to_load,
            bscans_to_load=[bscan_info.index],
        )
        return loaded_bscan

    def __len__(self):
        """Return the number of BScans in the dataset."""
        return len(self.bscan_list)


class BscanSampler(Sampler):
    """Sampler for BScans loaded from EMAT sensor data files."""

    len_dataset: int
    len_sampler: int
    indices: np.ndarray[int]

    def __init__(self, dataset: Dataset, fraction: float):
        """Initialize the BscanDataset."""
        self.len_dataset = len(dataset)
        self.len_sampler = int(self.len_dataset * fraction)

        if self.len_sampler == 0:
            raise ValueError(
                f"Fraction {fraction} too small for dataset of size {self.len_dataset}"
            )

        self.indices = np.sort(np.random.choice(self.len_dataset, self.len_sampler, replace=False))

    def __iter__(self):
        """Iterate over the indices in the dataset."""
        return iter(self.indices)

    def __len__(self):
        """Return the number of BScans in the sampled dataset."""
        return self.len_sampler


def embed_bscan_dataset(
    dataloader: torch.utils.data.DataLoader,
    model: BaseAutoEncoder,
    logger: Logger | None = None,
) -> list[Embedding]:
    """
    Embeds all BScans in a BscanDataset using the provided model.

    Args:
        dataloader (torch.utils.data.DataLoader): The DataLoader providing batches of BScans.
        model (BaseAutoEncoder): The model used to embed the BScans.

    Returns:
        list[tuple[BScan, list[torch.Tensor]]]: A list of tuples, each containing a BScan and its
        corresponding embeddings.
    """
    embeddings = []
    model.encoder.eval()
    with torch.no_grad():
        for batch_idx, (bscans_batched, timestamps_batched) in enumerate(dataloader):
            bscans_batched = bscans_batched.to(model.encoder.device)  # noqa: PLW2901
            embedding_array = model.encoder(bscans_batched).detach().cpu().numpy()

            for embedding_data, timestamp in zip(embedding_array, timestamps_batched):
                embeddings.append(Embedding(timestamp=timestamp, embedding_data=embedding_data))
            if logger:
                logger.info(
                    f"Generated embeddings for {(batch_idx + 1) * embedding_array.shape[0]}"
                    f" of {len(dataloader.sampler) * embedding_array.shape[0]} bscans in test set"
                )
    return embeddings


def compose_bscans_to_two_channel_tensor(
    batch: list[list[BScan]],
) -> tuple[torch.Tensor, np.ndarray]:
    """
    Collate a list of BScan data objects into a batched tensor with two channels (2C, real, imag).

    Args:
        batch: List of lists of BScan objects to collate.
    Returns:
        Batched tensor of shape (batch_size, 2, measurements, bscan length, ascan length).
    """

    combined, timestamps = compose_bscans_to_tensor(batch=batch)

    combined = combined.view(
        combined.shape[0] * combined.shape[1], 1, combined.shape[2], combined.shape[3]
    )
    return combined, timestamps


def compose_bscans_to_tensor(batch: list[list[BScan]]) -> tuple[torch.Tensor, np.ndarray]:
    """
    Collate a list of channeled BScan data objects into a batched tensor with two Nx2 channels

    Args:
        batch: List of lists of BScan objects to collate.
    Returns:
        Batched tensor of shape (batch_size, 2*measurements, bscan length, ascan length) holding
        the BScan data and np.ndarray of shape (batch_size) holding the corresponding timestamps.
    """
    timestamps = [bscan.timestamp for bscan_list in batch for bscan in bscan_list]

    real = np.stack([bscan.scan_data.real for bscan_list in batch for bscan in bscan_list])
    imag = np.stack([bscan.scan_data.imag for bscan_list in batch for bscan in bscan_list])
    combined = np.stack([real, imag], axis=2).reshape(
        real.shape[0], real.shape[1] * 2, real.shape[2], real.shape[3]
    )
    return torch.from_numpy(combined).float(), np.array(timestamps)
