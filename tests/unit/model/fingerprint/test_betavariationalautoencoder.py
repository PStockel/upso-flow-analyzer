import torch

from flowanalyzer.model.fingerprint.betavariationalautoencoder import BetaVariationalAutoEncoder


def test_betavariationalautoencoder():
    """
    Tests the BetaVariationalAutoEncoder with mock data.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_size = (103, 128)
    batch_size = 32
    input_channels = 32
    base_channels = 64
    num_stages = 3
    blocks_per_stage = 1
    embedding_size = 256
    beta = 0.0002
    momentum = 0.9
    weight_decay = 1e-4

    input_tensor = torch.rand(batch_size, input_channels, *input_size).to(device)

    model = BetaVariationalAutoEncoder(
        input_size=input_size,
        input_channels=input_channels,
        output_channels=input_channels,
        base_channels=base_channels,
        num_stages=num_stages,
        blocks_per_stage=blocks_per_stage,
        embedding_size=embedding_size,
        beta=beta,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    output_tensor, mean, log_var = model.forward_with_mean_and_log_var(input_tensor)

    assert input_tensor.shape == output_tensor.shape, (
        "Shape mismatch between input and output tensor."
    )
    assert mean.detach().cpu().numpy().shape == (batch_size, embedding_size), (
        f"Shape of mean {mean.shape} does not match ({batch_size}, {embedding_size})."
    )
    assert log_var.detach().cpu().numpy().shape == (batch_size, embedding_size), (
        f"Shape of mean {mean.shape} does not match ({batch_size}, {embedding_size})."
    )
