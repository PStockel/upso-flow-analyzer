"""
Catalog related utility classes and functions.
"""

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field

CatalogIdentifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]+$")]


class CatalogEntry(BaseModel):
    """
    Represents a catalog entry with catalog, schema, and table identifiers.
    """

    catalog_name: CatalogIdentifier
    schema_name: CatalogIdentifier
    table_name: CatalogIdentifier

    @property
    def full_name(self) -> str:
        """
        Return the three level identifier in the format 'catalog.schema.table'.
        """
        return f"{self.catalog_name}.{self.schema_name}.{self.table_name}"

    @property
    def blob_storage_path(self) -> str:
        """
        Return the blob storage path in the format 'schema/table'.
        """
        return f"{self.catalog_name}/{self.schema_name}/{self.table_name}"


class CatalogEntries(Enum):
    """
    Enum for predefined catalog entries in the system.
    """

    EMLICHHEIM_FLOW_DATA = CatalogEntry(
        catalog_name="fpa", schema_name="emlichheim", table_name="flow_velocity"
    )
