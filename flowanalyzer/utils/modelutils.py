"""Utility functions for model handling in FlowAnalyzer."""

from torch import nn


def get_activation_fn(name: str = "relu", **kwargs) -> nn.Module:
    """Get activation function by name with support for keyword arguments.

    Args:
        name: Name of the activation function (default: "relu")
        **kwargs: Keyword arguments to pass to the activation function constructor

    Returns:
        An instance of the requested activation function

    Raises:
        ValueError: If the activation function name is not supported
    """
    activation_functions = {
        "relu": nn.ReLU,
        "leaky_relu": nn.LeakyReLU,
        "elu": nn.ELU,
        "selu": nn.SELU,
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
    }

    if name.lower() in activation_functions:
        return activation_functions[name](**kwargs)
    else:
        raise ValueError(
            f"Activation function '{name}' is not supported. "
            f"Supported functions: {', '.join(activation_functions.keys())}"
        )
