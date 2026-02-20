"""Tests for PretrainedConvNextAutoEncoder."""

import numpy as np
import torch

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.model.fingerprint.pretrainedconvnextencoder import (
    PretrainedConvNextAutoEncoder,
)


def test_pretrainedconvnextautoencoder_initialization():
    """
    Tests the PretrainedConvNextAutoEncoder initialization.
    """
    model = PretrainedConvNextAutoEncoder(
        name="test_convnext",
        run_id="test_run",
        convnext_type="convnext_tiny",
        weights=None,  # Don't download weights for faster testing
    )

    assert model is not None
    assert model.encoder is not None
    assert model.decoder is None


def test_pretrainedconvnextautoencoder_forward():
    """
    Tests the PretrainedConvNextAutoEncoder forward pass with mock data.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = PretrainedConvNextAutoEncoder(
        name="test_convnext",
        run_id="test_run",
        convnext_type="convnext_tiny",
        weights=None,  # Don't download weights for faster testing
    )

    # Create a mock input tensor (batch_size, channels, height, width)
    # ConvNext expects ImageNet-like input: 3 channels, 224x224
    batch_size = 2
    channels = 3
    height = 224
    width = 224

    input_tensor = torch.rand(batch_size, channels, height, width).to(device)

    # Perform forward pass
    with torch.no_grad():
        output_tensor = model.forward(input_tensor)

    assert output_tensor is not None
    assert output_tensor.shape[0] == batch_size
    # ConvNext tiny should output 768-dimensional features
    assert len(output_tensor.shape) >= 2


def test_pretrainedconvnextautoencoder_get_bscan_embedding():
    """
    Tests the get_bscan_embedding method with mock BScan data.
    """
    model = PretrainedConvNextAutoEncoder(
        name="test_convnext",
        run_id="test_run",
        convnext_type="convnext_tiny",
        weights=None,  # Don't download weights for faster testing
    )

    # Create a mock BScan with complex data
    batch_size = 2
    height = 224
    width = 224
    scan_data = np.random.random((batch_size, height, width)) + 1j * np.random.random(
        (batch_size, height, width)
    )

    bscan = BScan(
        timestamp=0.0,
        scan_data=scan_data,
        ascan_sampling_time=0.1,
        source_file=None,
        measurement_names=["test1", "test2"],
    )

    # Get channeled BScan (converts complex to 3 channels)
    channeled_bscan = model.get_channeled_bscan(bscan)

    assert channeled_bscan.scan_data.shape == (batch_size, 3, height, width)

    # Get embedding
    embedding = model.get_bscan_embedding(channeled_bscan)

    assert embedding is not None
    assert embedding.embedding_data is not None
    assert embedding.embedding_data.shape[0] == batch_size
