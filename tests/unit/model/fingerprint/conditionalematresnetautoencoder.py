import torch

from flowanalyzer.model.fingerprint.conditionalematresnetautoencoder import (
    ConditionalEmatResNetAutoEncoder,
)


def test_conditionalematresnetautoencoder():
    """
    Tests the ConditionalEmatResNetAutoEncoder with mock data.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_size = (103, 128)
    batch_size = 32
    input_channels = 32
    base_channels = 64
    num_stages = 3
    blocks_per_stage = 1
    embedding_size = 256
    reconstruction_loss_scaling = (1.0,)
    orthogonality_loss_scaling = (0.1,)
    momentum = 0.9
    weight_decay = 1e-4

    input_tensor = torch.rand(batch_size, input_channels, *input_size).to(device)
    temperature_tensor = torch.rand(batch_size).to(device)

    model = ConditionalEmatResNetAutoEncoder(
        input_size=input_size,
        input_channels=input_channels,
        output_channels=input_channels,
        base_channels=base_channels,
        num_stages=num_stages,
        blocks_per_stage=blocks_per_stage,
        embedding_size=embedding_size,
        reconstruction_loss_scaling=reconstruction_loss_scaling,
        orthogonality_loss_scaling=orthogonality_loss_scaling,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    output_tensor, embedding = model.forward_with_embedding(
        input_tensor, temperature_tensor=temperature_tensor
    )

    assert input_tensor.shape == output_tensor.shape, (
        "Shape mismatch between input and output tensor."
    )
    assert embedding.detach().cpu().numpy().shape == (batch_size, embedding_size), (
        "Shape mismatch between input and output tensor."
    )
