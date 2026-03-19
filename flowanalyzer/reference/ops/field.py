"""Ops for loading field mapping data from storage."""

from dagster import OpExecutionContext, Out, Output, op
from flowanalyzer.reference.core.field import FieldMapping
from flowanalyzer.utils.storeutils import load_from_yaml


@op(
    required_resource_keys={"reference_output_storage"},
    out={"field_mapping": Out()},
)
def load_field_mapping_op(
    context: OpExecutionContext,
) -> Output[FieldMapping]:
    """Load field mapping data from storage.

    Args:
        context: Dagster op execution context providing resources and logging.

    Returns:
        Dictionary containing the field mapping data.
    """
    field_mapping_dict = load_from_yaml(
        input_storage=context.resources.reference_output_storage, file_path="mapping.yaml"
    )

    field_mapping = FieldMapping(field_mapping_dict)

    context.log.info(
        f"Loaded dictionary with {len(field_mapping_dict)} entries from 'mapping.yaml' and "
        f"converted it to field mappings object"
    )
    return Output(field_mapping, "field_mapping")
