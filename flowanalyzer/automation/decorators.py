"""Decorators for automatic MLflow logging in Dagster assets."""

import functools
import inspect
from collections.abc import Callable
from typing import Any

from dagster import AssetExecutionContext, Output

from flowanalyzer.data.baseauxiliarymodel import BaseAuxiliaryModel
from flowanalyzer.data.baseparameters import BaseParameters
from flowanalyzer.versioning.utils import save_config_to_run, save_parameter_to_run


def with_mlflow_config_saving(func: Callable) -> Callable:
    """Wraps a Dagster asset to automatically save configuration outputs to MLflow.

    This decorator intercepts the execution of an asset. It handles both generator-based
    assets (using `yield`, like @multi_asset) and return-based assets (@asset).

    If the asset outputs a value where the associated name (either the explicit
    output name or the asset name itself) contains the string "config",
    it attempts to save that value as an artifact to the active MLflow run.

    If the MLflow save operation fails, the asset execution is marked as failed by
    raising the exception, ensuring data consistency.

    Args:
        func (Callable): The asset function to be wrapped.

    Returns:
        Callable: The wrapped function that handles the MLflow logging logic.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        """Extracts the context and processes the asset result."""
        context = _get_context(args, kwargs)
        if "inference" in context.job_name:
            context.log.info(
                "[Decorator] with_mlflow_config_saving is skipping MLflow logging for "
                "inference job."
            )
            return func(*args, **kwargs)
        result = func(*args, **kwargs)

        def save_logic(obj: Any, name: str):
            """Saves the object to MLflow if the name contains 'config'."""
            if "config" in name:
                _save_artifact(context=context, obj=obj, name=name, save_func=save_config_to_run)

        return _handle_asset_result(result=result, context=context, save_logic=save_logic)

    return wrapper


def with_mlflow_parameter_saving(func: Callable) -> Callable:
    """Wraps a Dagster asset to automatically save parameter outputs to MLFlow.

    This decorator filters outputs based on their name. If the name contains "parameters",
    "factor", or is exactly "result", it attempts to save the value to the active MLflow run.

    If the value is None, it logs a warning and skips saving.

    Args:
        func (Callable): The asset function to be wrapped.

    Returns:
        Callable: The wrapped function that handles the MLflow logging logic.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        """Extracts the context and processes the asset result."""
        context = _get_context(args=args, kwargs=kwargs)

        if "inference" in context.job_name:
            context.log.info(
                "[Decorator] with_mlflow_config_saving is skipping MLflow logging "
                "for inference job."
            )
            return func(*args, **kwargs)
        result = func(*args, **kwargs)

        def save_logic(obj: Any, name: str):
            """Saves the object to MLflow if the name matches target criteria."""
            # Filter logic adapted from the hook:
            # Check if 'parameters' or 'model' is in the name, OR if name is exactly 'result'

            if isinstance(obj, Output):
                obj = obj.value

            if obj is None:
                if context:
                    context.log.warning(f"[Decorator] '{name}' is None, skipping save to mlflow.")
                return

            if not (isinstance(obj, BaseParameters) or isinstance(obj, BaseAuxiliaryModel)):
                if context:
                    context.log.warning(
                        f"[Decorator] '{name}' is not a parameter or auxiliary "
                        "model, skipping save to mlflow."
                    )
                return

            _save_artifact(
                context=context, obj=obj, name=f"{name}", save_func=save_parameter_to_run
            )

        return _handle_asset_result(result=result, context=context, save_logic=save_logic)

    return wrapper


# --- Helper Functions ---
def _get_context(args: tuple, kwargs: dict) -> AssetExecutionContext | None:
    """Extracts the Dagster AssetExecutionContext from arguments.

    Iterates through positional arguments to find an instance of AssetExecutionContext.
    If not found, checks keyword arguments for 'context'.

    Args:
        args (tuple): Positional arguments passed to the decorated function.
        kwargs (dict): Keyword arguments passed to the decorated function.

    Returns:
        AssetExecutionContext: The execution context if found, else None.
    """
    context = next((arg for arg in args if isinstance(arg, AssetExecutionContext)), None)
    if not context:
        context = kwargs.get("context")
    return context


def _save_artifact(
    context: AssetExecutionContext, obj: Any, name: str, save_func: Callable
) -> None:
    """Executes the provided saving function with error handling and logging.

    Args:
        context (AssetExecutionContext): The dagster execution context for logging and resource
            access.
        obj (Any): The object/artifact to be saved.
        name (str): The name identifier for the artifact (used for logging).
        save_func (Callable): The function responsible for the actual saving logic
            (e.g., save_config_to_run).

    Raises:
        Exception: Re-raises any exception that occurs during saving to ensure the asset fails.
    """
    if not context:
        return

    try:
        mlflow_resource = context.resources.mlflow_resource
        save_func(
            obj,
            run_id=mlflow_resource.mlflow_run_id,
            subdir="",
            logger=context.log,
        )
        context.log.info(f"[Decorator] Saved '{name}' to mlflow artifacts.")
    except Exception as e:
        context.log.error(f"[Decorator] Failed to save '{name}' to mlflow: {e}")
        raise e


def _handle_asset_result(
    result: Any, context: AssetExecutionContext | None, save_logic: Callable
) -> Any:
    """Handles the result of the asset execution, supporting both generators and direct returns.

    If the result is a generator (yield), it iterates through events, applies the save logic
    to Output objects, and yields the events back.
    If the result is a direct return value, it applies the save logic using the asset name
    and returns the value.

    Args:
        result (Any): The return value of the decorated asset function.
        context (AssetExecutionContext, optional): The execution context.
        save_logic (Callable): A callback function (obj, name) -> None that contains the
            specific saving criteria and logic for the decorator.

    Returns:
        Any: A generator yielding events (if input was a generator) or the original return value.
    """

    # Case A: Generator (yield)
    if inspect.isgenerator(result):

        def generator_wrapper():
            """Wraps the generator to apply save logic on Output events."""
            for event in result:
                if isinstance(event, Output):
                    # Default to "result" if output_name is None
                    output_name = event.output_name or "result"
                    save_logic(obj=event.value, name=output_name)
                yield event

        return generator_wrapper()

    # Case B: Direct Return
    else:
        if context:
            asset_name = context.asset_key.path[-1]
            save_logic(obj=result, name=asset_name)
        return result
