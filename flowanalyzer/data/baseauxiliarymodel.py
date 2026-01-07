"""Abstract Baseclass for any auxiliary model class"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseAuxiliaryModel(ABC):
    """
    Abstract base class for auxiliary models.

    Auxillary models are used in addition to the main
    model. For example, an auxiliary model could be used to pre-process the data that goes into the
    main model, but it can also be a model that just provides additional information.
    The class should be used if the baseParameter class does not fit the use case.
    """

    train_data_len: int = 0

    def __init__(self, train_data_len: int = 0):
        """
        Initialize the auxiliary model class.

        Args:
            train_data_len: Total amount of data used for training the model. Defaults to 0.
        """

        self.train_data_len = train_data_len

    @classmethod
    @abstractmethod
    def get_file_path(cls, subdir: str | Path = "") -> Path:
        """
        Get the file path for saving/loading auxiliary model.

        Args:
            subdir: Subdirectory where the auxiliary model should be saved or loaded from

        Returns:
            Path: The file path for the auxiliary model
        """
        pass

    @abstractmethod
    def as_dict(self) -> dict[str, Any]:
        """
        Convert the parameters to a dictionary representation.

        Returns:
            dict: Dictionary representation of the parameters
        """
        return {"train_data_len": self.train_data_len}

    @abstractmethod
    def fit(self, data: list | dict, logger: logging.Logger | None = None) -> None:
        """
        Fit the model based on provided data.

        Args:
            data: List or dictionary of input data to calculate parameters from
            logger: Optional logger for logging information during the update process
        """
        pass

    @abstractmethod
    def apply(self, data: list | dict, logger: logging.Logger | None = None):
        """
        Apply the model to new data.

        Args:
            data: List or dictionary of input data to apply the model to
            logger: Optional logger for logging information during the application process

        Returns:
            The processed data after applying the model
        """
        pass

    @abstractmethod
    def validate(self) -> bool:
        """
        Validate the model. This default implementation covers basic checks for:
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

        if self.train_data_len < 0:
            raise ValueError(
                f"{self.__class__.__name__} 'train_data_len' "
                f"must be non-negative, got {self.train_data_len}."
            )

        return True
