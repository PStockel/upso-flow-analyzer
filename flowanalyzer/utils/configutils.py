"""! Utility functions for configuration management ."""

from logging import Logger


def are_configs_compatible(
    current_config: dict, reference_config: dict, logger: Logger | None = None
) -> bool:
    """
    Checks if a 'current_config' is compatible with a 'reference_config'.

    Compatibility means:
    1. Every key in 'current_config' must exist in 'reference_config'.
    2. The value for that key in 'current_config' must match the value
       in 'reference_config'.

    Args:
        current_config: The configuration being checked (candidate).
        reference_config: The established configuration (reference).
        logger: Logger for compatibility warnings.

    Returns:
        bool: True if compatible, False otherwise.
    """
    is_compatible = True
    for key, current_value in current_config.items():
        if key not in reference_config:
            logger.warning(
                f"Configuration key '{key}' is present in the current configuration "
                "but is missing from the reference configuration. Assuming incompatibility."
            )
            is_compatible = False

        elif reference_config[key] != current_value:
            logger.warning(
                f"Configuration mismatch for key '{key}'. "
                f"Current value: '{current_value}', Reference value: '{reference_config[key]}'."
            )
            is_compatible = False

    return is_compatible
