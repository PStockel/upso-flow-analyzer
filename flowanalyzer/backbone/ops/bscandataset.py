"""Bscan dataset and collation functions."""

from logging import Logger

import numpy as np
import torch

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder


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
    batch: list[BScan],
) -> tuple[torch.Tensor, np.ndarray]:
    """
    Collate a list of BScan data objects into a batched tensor with two channels (2C, real, imag).

    Args:
        batch: List of BScan objects to collate.
    Returns:
        Batched tensor of shape (batch_size, 2, measurements, bscan length, ascan length).
    """

    combined, timestamps = compose_bscans_to_tensor(batch=batch)

    combined = combined.view(
        combined.shape[0] * combined.shape[1], 1, combined.shape[2], combined.shape[3]
    )
    return combined, timestamps


def compose_bscans_to_tensor(batch: list[BScan]) -> tuple[torch.Tensor, np.ndarray]:
    """
    Collate a list of channeled BScan data objects into a batched tensor with two Nx2 channels

    Args:
        batch: List of BScan objects to collate.
    Returns:
        Batched tensor of shape (batch_size, 2*measurements, bscan length, ascan length) holding
        the BScan data and np.ndarray of shape (batch_size) holding the corresponding timestamps.
    """
    timestamps = [bscan.timestamp for bscan in batch]
    real = np.stack([bscan.scan_data.real for bscan in batch])
    imag = np.stack([bscan.scan_data.imag for bscan in batch])
    combined = np.stack([real, imag], axis=2).reshape(
        real.shape[0], real.shape[1] * 2, real.shape[2], real.shape[3]
    )
    return torch.from_numpy(combined).float(), np.array(timestamps)
