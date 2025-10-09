"""Bscan dataset and collation functions."""

import random
from logging import Logger

import torch
from torch.utils.data import IterableDataset

from flowanalyzer.data.sensor.bscan import load_bscans_from_file_list
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datasets.ops.datasetmetadata import DatasetMetadata
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder


class BscanDataset(IterableDataset):
    """Iterable dataset for BScans loaded from EMAT sensor data files."""

    dataset_metadata: DatasetMetadata
    files: list[EmatSensorDataFile]
    sampling_factor: float
    shuffle: bool
    measurements_to_load: list[str]

    def __init__(
        self,
        dataset_metadata: DatasetMetadata,
        files: list[EmatSensorDataFile],
        measurements_to_load: list[str],
        shuffle: bool = False,
        sampling_factor: float = 1.0,
    ):
        """Initialize the BscanDataset."""
        self.dataset_metadata = dataset_metadata
        self.files = files
        self.sampling_factor = sampling_factor
        self.shuffle = shuffle
        self.measurements_to_load = measurements_to_load

    def __iter__(self):
        """Iterate over the BScans in the dataset."""
        # Open file in read mode and yield each line
        if self.shuffle:
            random.shuffle(self.files)
        for file in self.files:
            bscans_loaded = load_bscans_from_file_list(
                sensor_files=[file],
                measurements_to_load=self.measurements_to_load,
                sampling_factor=self.sampling_factor,
                cleaned=True,
            )
            yield bscans_loaded

    def __len__(self):
        """Return the number of BScans in the dataset."""
        return len(self.files)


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
                    f" of {len(dataloader.dataset) * embedding_array.shape[0]} bscans in test set"
                )
    return embeddings
