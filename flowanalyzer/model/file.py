"""
Module for model file classes used in the BaseModel class.
"""

from pathlib import Path

from flowanalyzer.data.file import DataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage


class ModelFile(DataFile):
    """
    Class representing a model file.
    This class is used to handle model files in the flow analyzer.
    """

    def __init__(self, filepath: str | Path, storage: DataStorage):
        """
        Initializes the model file with an ID and model type.

        Args:
            filepath (str | Path): Path to the model file in model_storage.
            storage (DataStorage): Data storage object for the model file
        """
        super().__init__(filepath=filepath, storage=storage)
