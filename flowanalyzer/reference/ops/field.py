"""Ops for loading field mapping data from storage."""

from dagster import OpExecutionContext, op
from flowanalyzer.reference.core.field import FieldMapping
from flowanalyzer.utils.storeutils import load_from_yaml


@op(
    required_resource_keys={"reference_output_storage", "set_configuration"},
)
def load_field_mapping_op(
    context: OpExecutionContext,
) -> FieldMapping:
    """Load field mapping data from storage.

    Args:
        context: Dagster op execution context providing resources and logging.

    Returns:
        FieldMapping: An object containing the field mapping information described in the
            mapping.yaml for the field.
    """
    if context.resources.set_configuration:
        context.log.info("Configuration mode: returning empty FieldMapping")
        return FieldMapping({})

    field_mapping_dict = load_from_yaml(
        input_storage=context.resources.reference_output_storage, file_path="mapping.yaml"
    )

    field_mapping = FieldMapping(field_mapping_dict)

    context.log.info(
        f"Loaded dictionary with {len(field_mapping_dict)} entries from 'mapping.yaml' and "
        f"converted it to FieldMapping object"
    )
    return field_mapping
