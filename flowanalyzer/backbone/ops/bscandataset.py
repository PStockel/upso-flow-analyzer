"""Bscan dataset and collation functions."""

from logging import Logger

import torch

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
    input_samples = 0

    with torch.no_grad():
        for _, batch in enumerate(dataloader):
            timestamps_batched = batch["timestamps"]
            bscans_batched = batch["input_tensor"].to(model.encoder.device)
            embedding_array = model.encoder(bscans_batched).detach().cpu().numpy()

            for embedding_data, timestamp in zip(embedding_array, timestamps_batched):
                embeddings.append(Embedding(timestamp=timestamp, embedding_data=embedding_data))

            if logger:
                input_samples += bscans_batched.shape[0]
                logger.info(
                    f"Generated embeddings for {input_samples}"
                    f" of {len(dataloader.sampler)} files in test set"
                )

    return embeddings
