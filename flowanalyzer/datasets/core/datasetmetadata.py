"""Dataset metadata operations."""

import re
from logging import Logger
from pathlib import Path

import pandas as pd

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.configutils import are_configs_compatible
from flowanalyzer.utils.filenames import Filenames
from flowanalyzer.utils.storeutils import load_from_json, store_in_json

VERSION_DIR_PATTERN = re.compile(r"^v(\d+)$")


def build_version_dir(version: int) -> str:
    """Build a version directory name from a version number.

    Args:
        version: Version number (must be non-negative).

    Returns:
        Version directory name, e.g. "v0", "v1".

    Raises:
        ValueError: If version is negative.
    """
    if version < 0:
        raise ValueError(f"Version must be non-negative, got {version}")
    return f"v{version}"


def _get_latest_version(dataset_storage: DataStorage, name: str) -> int | None:
    """Find the latest (highest) version number for a dataset in storage.

    Scans the dataset root directory for version directories matching the pattern ``v{N}``
    and returns the highest version number found.

    Args:
        dataset_storage: DataStorage to scan.
        name: Name of the dataset.

    Returns:
        The latest version number, or None if no versions exist.
    """
    if not dataset_storage.exists(Path(name)):
        return None

    entries = dataset_storage.ls(Path(name))
    version_numbers = [
        int(match.group(1))
        for entry in entries
        if (match := VERSION_DIR_PATTERN.match(Path(entry).name))
    ]
    if not version_numbers:
        return None
    return max(version_numbers)


class DatasetMetadata:
    """Metadata for a dataset.

    Attributes:
        name: Name of the dataset.
        version: Version number of the dataset.
        logged_bscans: DataFrame with logged BScan information.
        contained_runs: Set of Dagster run IDs that contributed to this dataset.
        config: Configuration dictionary describing dataset parameters.
        sub_dir: Subdirectory name (e.g. train, test, val).
    """

    name: str
    version: int
    logged_bscans: pd.DataFrame
    contained_runs: set[str]
    config: dict
    sub_dir: str

    def __init__(
        self,
        name: str,
        config: dict,
        sub_dir: str,
        version: int = 0,
        logged_bscans: pd.DataFrame | None = None,
        contained_runs: set[str] | None = None,
    ):
        """Initialize the DatasetMetadata object.

        Args:
            name: Name of the dataset.
            config: Configuration dictionary for the dataset.
            sub_dir: Subdirectory name (e.g. train, test, val).
            version: Version number of the dataset. Defaults to 0.
            logged_bscans: DataFrame with logged BScan information.
            contained_runs: Set of run IDs that contributed data.

        Raises:
            ValueError: If version is negative.
        """
        if version < 0:
            raise ValueError(f"Version must be non-negative, got {version}")
        self.name = name
        self.version = version
        self.logged_bscans = logged_bscans if logged_bscans is not None else pd.DataFrame()
        self.contained_runs = contained_runs if contained_runs is not None else set()
        self.config = config
        self.sub_dir = sub_dir

    def _versioned_root_path(self) -> Path:
        """Build the versioned root path for this dataset.

        Returns:
            Path like ``{name}/v{version}``.
        """
        return Path(self.name, build_version_dir(self.version))

    def versioned_data_path(self, *parts: str) -> Path:
        """Build a path under the versioned dataset root.

        Constructs a path relative to the dataset storage root that includes the
        dataset name, version directory, subdirectory, and any additional path parts.

        Args:
            *parts: Additional path segments to append after the subdirectory.

        Returns:
            Path like ``{name}/v{version}/{sub_dir}/{parts...}``.
        """
        return (
            self._versioned_root_path() / self.sub_dir / Path(*parts)
            if parts
            else self._versioned_root_path() / self.sub_dir
        )

    def to_dict(self, minimal: bool = True) -> dict:
        """Convert the DatasetMetadata to a dictionary.

        All fields are included unless minimal is set to True. Then sub_dir, logged_bscans
        and contained_runs are returned as default values.

        Args:
            minimal: Excludes sub_dir, logged_bscans and contained_runs in the
                dictionary for a minimal representation.

        Returns:
            Dictionary representation of the DatasetMetadata.
        """
        return {
            "name": self.name,
            "version": self.version,
            "sub_dir": self.sub_dir if not minimal else "",
            "logged_bscans": self.logged_bscans.to_dict(orient="records") if not minimal else [],
            "contained_runs": list(self.contained_runs) if not minimal else [],
            "config": self.config,
        }

    @classmethod
    def from_dict(cls, metadata_dict: dict) -> "DatasetMetadata":
        """Create a DatasetMetadata object from a dictionary.

        Args:
            metadata_dict: Dictionary containing the dataset metadata.

        Returns:
            The created DatasetMetadata object.
        """
        return cls(
            name=metadata_dict["name"],
            version=metadata_dict.get("version", 0),
            config=metadata_dict["config"],
            sub_dir=metadata_dict["sub_dir"],
            logged_bscans=pd.DataFrame(metadata_dict["logged_bscans"]),
            contained_runs=set(metadata_dict["contained_runs"]),
        )

    def update(self, logged_bscans: pd.DataFrame, run_id: str):
        """Update the DatasetMetadata with a new run and the corresponding bscans.

        Args:
            logged_bscans: DataFrame with the logged bscans of the new run.
            run_id: ID of the new run.
        """
        self.logged_bscans = pd.concat([self.logged_bscans, logged_bscans])
        self.contained_runs.add(run_id)

    def log_dataset(self, dataset_storage: DataStorage):
        """Log the dataset metadata in the given data storage.

        Delegates to :func:`save_dataset_metadata` which stores metadata in the versioned
        subdirectory (full information) and in the versioned root of the dataset
        (only config, name, and version).

        Args:
            dataset_storage: DataStorage to store the metadata in.
        """
        save_dataset_metadata(dataset_metadata=self, dataset_storage=dataset_storage)


def save_dataset_metadata(
    dataset_metadata: DatasetMetadata,
    dataset_storage: DataStorage,
):
    """Save the dataset metadata in the given data storage.

    Metadata is stored in the versioned subdirectory (full information) and in the
    versioned root of the dataset (only config, name, and version). Metadata in the
    root is used to store parameters that are the same for all subdirectories.

    Path structure: ``{name}/v{version}/{sub_dir}/metadata.json`` (full)
    and ``{name}/v{version}/metadata.json`` (minimal/root).

    Args:
        dataset_metadata: DatasetMetadata to store.
        dataset_storage: DataStorage to store the metadata in.
    """
    versioned_root = dataset_metadata._versioned_root_path()

    store_in_json(
        output_storage=dataset_storage,
        file_path=versioned_root / dataset_metadata.sub_dir / Filenames.dataset_metadata,
        data=dataset_metadata.to_dict(minimal=False),
    )

    store_in_json(
        output_storage=dataset_storage,
        file_path=versioned_root / Filenames.dataset_metadata,
        data=dataset_metadata.to_dict(minimal=True),
    )


def load_dataset_metadata(
    dataset_storage: DataStorage,
    name: str,
    version: int,
    sub_dir: str | None = None,
) -> DatasetMetadata:
    """Load metadata of a dataset stored in the given data storage and sub dir.

    Args:
        dataset_storage: DataStorage to load the metadata from.
        name: Name of the dataset.
        version: Version number of the dataset to load.
        sub_dir: Optional subdirectory of the dataset.

    Returns:
        The loaded dataset metadata.

    Raises:
        FileNotFoundError: If the metadata file does not exist at given storage.
    """
    version_dir = build_version_dir(version)

    file_path = (
        Path(name, version_dir, sub_dir, Filenames.dataset_metadata)
        if sub_dir
        else Path(name, version_dir, Filenames.dataset_metadata)
    )

    if dataset_storage.exists(file_path):
        metadata = DatasetMetadata.from_dict(
            load_from_json(
                input_storage=dataset_storage,
                file_path=file_path,
            )
        )
        return metadata

    raise FileNotFoundError(
        f"Metadata file not found for dataset '{name}' v{version}"
        + (f" in '{sub_dir}'." if sub_dir else ".")
    )


def load_or_create_dataset_metadata(
    dataset_storage: DataStorage,
    name: str,
    sub_dir: str,
    config: dict,
    logger: Logger,
    version: int | None = None,
) -> DatasetMetadata:
    """Load or create dataset metadata with version control.

    When ``version`` is an explicit integer, that exact version is used. If the version
    already exists in storage, config compatibility is validated. If the version does not
    exist, a new DatasetMetadata is created at that version.

    When ``version`` is None (auto mode), the function finds the latest existing version
    and checks config compatibility. If compatible, the existing version is reused.
    If incompatible, a new version is automatically created (auto-increment).
    If no versions exist yet, version 0 is created.

    Args:
        dataset_storage: DataStorage to load the metadata from.
        name: Name of the dataset.
        sub_dir: Subdirectory of the dataset (e.g. train, test, val).
        config: Configuration of the dataset.
        logger: Logger.
        version: Explicit version number, or None for auto-detect/increment.

    Returns:
        The loaded or newly created dataset metadata.

    Raises:
        ValueError: If the existing metadata config is not compatible with the current
            config when using an explicit version.
    """
    if version is not None:
        return _load_or_create_explicit_version(
            dataset_storage=dataset_storage,
            name=name,
            sub_dir=sub_dir,
            config=config,
            logger=logger,
            version=version,
        )

    return _load_or_create_auto_version(
        dataset_storage=dataset_storage,
        name=name,
        sub_dir=sub_dir,
        config=config,
        logger=logger,
    )


def _load_or_create_explicit_version(
    dataset_storage: DataStorage,
    name: str,
    sub_dir: str,
    config: dict,
    logger: Logger,
    version: int,
) -> DatasetMetadata:
    """Load or create metadata for an explicit version.

    Args:
        dataset_storage: DataStorage to load the metadata from.
        name: Name of the dataset.
        sub_dir: Subdirectory of the dataset (e.g. train, test, val).
        config: Configuration of the dataset.
        logger: Logger.
        version: Explicit version number to use.

    Returns:
        The loaded or newly created dataset metadata.

    Raises:
        ValueError: If the existing metadata config is not compatible with the current config.
    """
    version_dir = build_version_dir(version)

    # Check if subset-specific metadata exists for this version
    subset_path = Path(name, version_dir, sub_dir, Filenames.dataset_metadata)
    if dataset_storage.exists(subset_path):
        metadata = load_dataset_metadata(
            dataset_storage=dataset_storage, name=name, version=version, sub_dir=sub_dir
        )
        logger.info(
            f"Dataset '{name}' v{version} metadata for subset '{sub_dir}' found. Checking config."
        )
        _validate_config_compatibility(
            reference_config=metadata.config,
            current_config=config,
            logger=logger,
            name=name,
            version=version,
            sub_dir=sub_dir,
        )
        logger.info(f"Dataset '{name}' v{version} config for subset '{sub_dir}' validated.")
        return metadata

    # Check if global (root) metadata exists for this version
    global_path = Path(name, version_dir, Filenames.dataset_metadata)
    if dataset_storage.exists(global_path):
        logger.info(
            f"Dataset '{name}' v{version} metadata for subset '{sub_dir}' not found. "
            f"Checking global dataset metadata."
        )
        ref_metadata = load_dataset_metadata(
            dataset_storage=dataset_storage, name=name, version=version, sub_dir=None
        )
        _validate_config_compatibility(
            reference_config=ref_metadata.config,
            current_config=config,
            logger=logger,
            name=name,
            version=version,
            sub_dir=sub_dir,
        )
        logger.info(
            f"No dataset config for subset '{sub_dir}' found, but config matches the "
            f"previous global dataset config of v{version}. New dataset metadata for "
            f"subset '{sub_dir}' will be created."
        )
    else:
        logger.info(
            f"No existing metadata found for dataset '{name}' v{version}. "
            f"Creating new dataset metadata for subset '{sub_dir}'."
        )

    return DatasetMetadata(name=name, config=config, sub_dir=sub_dir, version=version)


def _load_or_create_auto_version(
    dataset_storage: DataStorage,
    name: str,
    sub_dir: str,
    config: dict,
    logger: Logger,
) -> DatasetMetadata:
    """Load or create metadata with automatic version detection and increment.

    Finds the latest existing version and checks config compatibility. If compatible,
    reuses the existing version. If incompatible, creates the next version.
    If no versions exist, creates version 0.

    Args:
        dataset_storage: DataStorage to load the metadata from.
        name: Name of the dataset.
        sub_dir: Subdirectory of the dataset (e.g. train, test, val).
        config: Configuration of the dataset.
        logger: Logger.

    Returns:
        The loaded or newly created dataset metadata.
    """
    latest_version = _get_latest_version(dataset_storage, name)

    # No versions exist → create v0
    if latest_version is None:
        logger.info(
            f"No existing versions found for dataset '{name}'. "
            f"Creating new dataset metadata v0 for subset '{sub_dir}'."
        )
        return DatasetMetadata(name=name, config=config, sub_dir=sub_dir, version=0)

    # Try loading subset-specific metadata for the latest version
    version_dir = build_version_dir(latest_version)
    subset_path = Path(name, version_dir, sub_dir, Filenames.dataset_metadata)
    if dataset_storage.exists(subset_path):
        metadata = load_dataset_metadata(
            dataset_storage=dataset_storage,
            name=name,
            version=latest_version,
            sub_dir=sub_dir,
        )
        if are_configs_compatible(
            reference_config=metadata.config, current_config=config, logger=logger
        ):
            logger.info(
                f"Dataset '{name}' v{latest_version} metadata for subset '{sub_dir}' found "
                f"and config is compatible. Reusing existing version."
            )
            return metadata

        # Incompatible → auto-increment
        next_version = latest_version + 1
        logger.info(
            f"Config incompatible with existing dataset '{name}' v{latest_version} "
            f"subset '{sub_dir}'. Auto-incrementing to v{next_version}."
        )
        return DatasetMetadata(name=name, config=config, sub_dir=sub_dir, version=next_version)

    # No subset metadata, try global metadata for the latest version
    global_path = Path(name, version_dir, Filenames.dataset_metadata)
    if dataset_storage.exists(global_path):
        ref_metadata = load_dataset_metadata(
            dataset_storage=dataset_storage, name=name, version=latest_version, sub_dir=None
        )
        if are_configs_compatible(
            reference_config=ref_metadata.config, current_config=config, logger=logger
        ):
            logger.info(
                f"Global metadata for dataset '{name}' v{latest_version} is compatible. "
                f"Creating new subset '{sub_dir}' metadata for v{latest_version}."
            )
            return DatasetMetadata(
                name=name, config=config, sub_dir=sub_dir, version=latest_version
            )

        # Incompatible → auto-increment
        next_version = latest_version + 1
        logger.info(
            f"Config incompatible with global metadata of dataset '{name}' "
            f"v{latest_version}. Auto-incrementing to v{next_version}."
        )
        return DatasetMetadata(name=name, config=config, sub_dir=sub_dir, version=next_version)

    # Latest version directory exists but has no metadata files → create at latest version
    logger.warning(
        f"Version directory v{latest_version} found for dataset '{name}' but contains "
        f"no metadata files. This may indicate a partially deleted dataset. "
        f"Creating new dataset metadata for subset '{sub_dir}'."
    )
    return DatasetMetadata(name=name, config=config, sub_dir=sub_dir, version=latest_version)


def _validate_config_compatibility(
    reference_config: dict,
    current_config: dict,
    logger: Logger,
    name: str,
    version: int,
    sub_dir: str,
) -> None:
    """Validate that two configs are compatible, raising ValueError if not.

    Args:
        reference_config: The existing/reference configuration.
        current_config: The new/current configuration to validate.
        logger: Logger.
        name: Dataset name (for error message).
        version: Version number (for error message).
        sub_dir: Subset name (for error message).

    Raises:
        ValueError: If configs are not compatible.
    """
    if not are_configs_compatible(
        reference_config=reference_config, current_config=current_config, logger=logger
    ):
        raise ValueError(
            f"Existing metadata config for dataset '{name}' v{version} does not match the "
            f"current config for subset '{sub_dir}'. Change the subset config to match the "
            f"previous config or use a different version."
        )
