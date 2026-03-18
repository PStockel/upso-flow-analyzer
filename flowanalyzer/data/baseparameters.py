"""Abstract Baseclass for any parameter class"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from flowanalyzer.utils.validationutils import are_equal, validate_finite_values


class BaseParameters(ABC):
    """
    Abstract base class for parameters.

    This class defines the common interface that all parameter
    classes should implement, ensuring consistency across different data types
    (embeddings, flow data, sensor data, etc.).
    """

    total_data_seen: int

    def __init__(self, total_data_seen: int = 0):
        """
        Initialize the parameters.

        Args:
            total_data_seen: Total amount of data seen for these parameters. Defaults to 0.
        """
        self.total_data_seen = total_data_seen

    @classmethod
    @abstractmethod
    def get_file_path(cls, subdir: str | Path = "") -> Path:
        """
        Get the file path for saving/loading parameters.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from

        Returns:
            Path: The file path for the parameters
        """
        pass

    def as_dict(self) -> dict[str, Any]:
        """
        Convert the parameters to a dictionary representation.

        Returns:
            dict: Dictionary representation of the parameters
        """
        return {"total_data_seen": self.total_data_seen}

    @abstractmethod
    def update(self, data: list | dict, logger: logging.Logger | None = None) -> None:
        """
        Update/fit the parameters based on provided data.

        Args:
            data: List or dictionary of input data to calculate parameters from
            logger: Optional logger for logging information during the update process
        """
        pass

    @abstractmethod
    def apply(self, data: list | dict, logger: logging.Logger | None = None, **kwargs) -> Any:
        """
        Apply the model to new data.

        Args:
            data: List or dictionary of input data to apply the model to
            logger: Optional logger for logging information during the application process
            **kwargs: Additional keyword arguments for applying the model
        Returns:
            The processed data after applying the model
        """
        pass

    @abstractmethod
    def validate(self) -> bool:
        """
        Validate the parameters. This default implementation covers basic checks for:
          None values and a negative total_data_seen.
          For more specific checks, override this method in the child class or extend it.

        Returns:
            bool: True if parameters are valid

        Raises:
            ValueError: if parameters are invalid
        """

        params_dict = self.as_dict()
        for param_name, param in params_dict.items():
            if param is None:
                raise ValueError(
                    f"{self.__class__.__name__} parameter '{param_name}' is None, which is invalid."
                )

        if self.total_data_seen < 0:
            raise ValueError(
                f"{self.__class__.__name__} 'total_data_seen' "
                f"must be non-negative, got {self.total_data_seen}."
            )

        return True

    def _validate_data_quality(self, skip_keys: list[str] | None = None) -> None:
        """Validate data quality of parameters

        Args:
            skip_keys: List of attribute keys from as_dict() to ignore during validation
                        Can be used to skip non-numeric or non-comparable parameters

        Raises:
            ValueError: if parameters contain non-finite values
        """
        params_dict = self.as_dict().copy()
        if skip_keys:
            for key in skip_keys:
                params_dict.pop(key, None)
        try:
            validate_finite_values(params_dict)
        except ValueError as e:
            raise ValueError(f"{self.__class__.__name__} contains non-finite values: {e}") from e

    def _validate_state_consistency(self, skip_keys: list[str] | None = None) -> None:
        """Validate initial and processed state of parameters. Compares the default initialization
        state of the parameters to the current state. In this valdidation, it is assumed that
        numeric parameters should be at their default values when no data has been processed
        (total_data_seen==0). Once data has been processed (total_data_seen>0),
        at least one of the numeric parameters should differ from the default values.
        If this is not the case, for example if only zero-data is given to the update function,
        a ValueError is raised indicating faulty input data.

        Args:
            skip_keys: List of attribute keys from as_dict() to ignore during validation.
                        Can be used to skip non-numeric or non-comparable parameters

        Raises:
            ValueError: if the intal state or processed state are faulty.
                    Inital state has to be equal to default state (for the numeric parameters)
                    Processed state has to differ from default state (for the numeric parameters)
        """
        init_defaults = self.__class__().as_dict()
        current_params = self.as_dict().copy()

        skip_set = {"total_data_seen"}
        if skip_keys:
            skip_set.update(skip_keys)

        for key in skip_set:
            current_params.pop(key, None)
            init_defaults.pop(key, None)

        numeric_params = {}
        for key in current_params.keys():
            current_val = current_params.get(key)
            default_val = init_defaults.get(key)

            if (
                current_val is not None
                and default_val is not None
                and not isinstance(current_val, (str, bool, type(None)))
            ):
                numeric_params[key] = (current_val, default_val)

        if not numeric_params:
            return

        equality_checks = [
            are_equal(ref_vals=current_val, target_vals=default_val)
            for current_val, default_val in numeric_params.values()
        ]

        all_default = all(equality_checks)

        if self.total_data_seen == 0 and not all_default:
            non_default_params = [
                key
                for key, (curr, default) in numeric_params.items()
                if not are_equal(ref_vals=curr, target_vals=default)
            ]
            raise ValueError(
                f"No data has been processed (total_data_seen == 0), "
                f"{self.__class__.__name__} parameters {non_default_params} "
                f"must be at default values"
            )

        if self.total_data_seen > 0 and all_default:
            default_params = [
                key
                for key, (curr, default) in numeric_params.items()
                if are_equal(ref_vals=curr, target_vals=default)
            ]
            raise ValueError(
                f"When data has been processed (total_data_seen > 0), "
                f"{self.__class__.__name__} parameters {default_params} "
                f"should not be at default values"
            )
