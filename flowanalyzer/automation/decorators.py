"""Decorators for automatic MLflow logging in Dagster assets."""

import cProfile
import functools
import inspect
import os
import pstats
from collections.abc import Callable
from pstats import Stats
from typing import Any

from dagster import AssetExecutionContext, OpExecutionContext, Output, SensorEvaluationContext
from flowanalyzer.data.baseauxiliarymodel import BaseAuxiliaryModel
from flowanalyzer.data.baseparameters import BaseParameters
from flowanalyzer.versioning.utils import save_config_to_run, save_parameter_to_run


def is_user_code(filename: str, focus_paths: list[str] | None) -> bool:
    """Determines if a file is user-defined code based on its path.

    If focus_paths is provided, only those paths are considered user code.
    Otherwise, excludes common library and system paths.

    Args:
        filename: The file path to evaluate.
        focus_paths: Optional list of folder names that define "User Code".

    Returns:
        True if the file is user-defined code, False otherwise.
    """
    if focus_paths:
        return any(fp in filename for fp in focus_paths)

    excluded_patterns = ("site-packages", "dist-packages", "lib/python")
    if any(pattern in filename for pattern in excluded_patterns):
        return False

    if filename.startswith(("<", "~")):
        return False

    return True


def profile_dagster_sensor(
    num_lines: int = 15, sort_by: str = "cumulative", focus_paths: list[str] | None = None
) -> Callable:
    """Profiles execution of Dagster sensor functions using cProfile.

    Tracks function call times and execution durations, separating user-defined
    project code from external library code based on file paths to provide
    insights into performance bottlenecks.

    Args:
        num_lines: Number of rows to show per section in the performance report.
        sort_by: Sorting metric for profiling statistics (e.g., 'cumulative', 'time').
        focus_paths: Optional list of folder names that define "User Code".
            e.g., ['flowanalyzer']. If None, defaults to current working directory.

    Returns:
        A decorator function that wraps the sensor function with profiling.
    """

    def decorator(func: Callable) -> Callable:
        """Decorator that adds profiling to the wrapped function.

        Args:
            func: The sensor function to be profiled.

        Returns:
            The wrapped function with profiling enabled.
        """

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            """Wrapper that executes profiling around the sensor function.

            Args:
                *args: Positional arguments for the wrapped function.
                **kwargs: Keyword arguments for the wrapped function.

            Returns:
                The return value of the wrapped function.
            """
            context = _extract_sensor_context(args, kwargs)
            profiler = cProfile.Profile()
            profiler.enable()

            try:
                return func(*args, **kwargs)
            finally:
                profiler.disable()
                stats = pstats.Stats(profiler)
                stats.sort_stats(sort_by)

                lib_stats, user_stats = _separate_user_and_lib_stats(stats, focus_paths)
                report = _generate_performance_report(
                    func_name=func.__name__,
                    user_stats=user_stats,
                    lib_stats=lib_stats,
                    stats=stats,
                    num_lines=num_lines,
                )
                _log_report(report, context)

        return wrapper

    return decorator


def _extract_sensor_context(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> SensorEvaluationContext | None:
    """Extracts the SensorEvaluationContext from function arguments.

    Args:
        args: Positional arguments passed to the decorated function.
        kwargs: Keyword arguments passed to the decorated function.

    Returns:
        The SensorEvaluationContext if found, None otherwise.
    """
    sensor_context = next((arg for arg in args if isinstance(arg, SensorEvaluationContext)), None)
    if not sensor_context:
        sensor_context = next(
            (val for val in kwargs.values() if isinstance(val, SensorEvaluationContext)),
            None,
        )
    return sensor_context


def _separate_user_and_lib_stats(
    stats: Stats, focus_paths: list[str] | None
) -> tuple[list[Any], list[Any]]:
    """Separates function call statistics into user code and library code.

    Args:
        stats: The pstats.Stats object containing profiling data.
        focus_paths: Optional list of folder names that define user code.

    Returns:
        A tuple containing (lib_stats, user_stats), where each is a list
        of function keys for external library code and user-defined code.
    """
    user_stats: list[Any] = []
    lib_stats: list[Any] = []

    for func_key in stats.fcn_list:  # type: ignore[attr-defined]
        filename, _, _ = func_key
        if is_user_code(filename=filename, focus_paths=focus_paths):
            user_stats.append(func_key)
        else:
            lib_stats.append(func_key)

    return lib_stats, user_stats


def _shorten_file_path(filename: str) -> str:
    """Shortens a file path for display purposes.

    Args:
        filename: The full file path to shorten.

    Returns:
        A shortened version of the path suitable for display.
    """
    if "site-packages" in filename:
        return filename.rsplit("site-packages/", maxsplit=1)[-1]

    try:
        return os.path.relpath(filename)
    except ValueError:
        return filename


def _format_table(title: str, stat_keys: list[Any], stats: Stats, num_lines: int) -> list[str]:
    """Formats profiling statistics as a readable table.

    Args:
        title: The title for the table section.
        stat_keys: List of function keys to include in the table.
        stats: The Stats object containing profiling data.
        num_lines: Maximum number of rows to display.

    Returns:
        A list of formatted strings representing the table.
    """
    if not stat_keys:
        return [f"\n=== {title} (No calls found) ==="]

    lines = [
        f"\n=== {title} (Top {num_lines}) ===",
        "-" * 100,
        f"{'Cum Time':<10} | {'Calls':<6} | {'Time/Call':<9} | {'Source Location'}",
        "-" * 100,
    ]

    for func_key in stat_keys[:num_lines]:
        filename, line, name = func_key
        _, ncalls, _, cumtime, _ = stats.stats[func_key]  # type: ignore[attr-defined]

        short_path = _shorten_file_path(filename)
        func_display = f"{short_path}:{line} ({name})"

        time_per_call = cumtime / ncalls if ncalls > 0 else 0.0
        lines.append(f"{cumtime:>8.3f}s  | {ncalls:>6} | {time_per_call:>7.4f}s  | {func_display}")

    return lines


def _generate_performance_report(
    func_name: str, user_stats: list[Any], lib_stats: list[Any], stats: Stats, num_lines: int
) -> str:
    """Generates a complete performance profiling report.

    Args:
        func_name: Name of the profiled function.
        user_stats: List of function keys for user-defined code.
        lib_stats: List of function keys for library code.
        stats: The Stats object containing profiling data.
        num_lines: Maximum number of rows per section.

    Returns:
        A formatted string containing the complete performance report.
    """
    log_lines = [f"Performance Profile: '{func_name}'"]
    log_lines.extend(_format_table("PROJECT CODE", user_stats, stats, num_lines))
    log_lines.extend(_format_table("EXTERNAL / LIBRARY CODE", lib_stats, stats, num_lines))

    return "\n".join(log_lines)


def _log_report(report: str, context: SensorEvaluationContext | None) -> None:
    """Logs the performance report using the appropriate logger.

    Args:
        report: The formatted performance report string.
        context: The sensor evaluation context, if available.
    """
    if context:
        context.log.info(report)
    else:
        print(report)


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
        """Extracts the context and processes the asset result.

        Args:
            *args: Positional arguments for the wrapped function.
            **kwargs: Keyword arguments for the wrapped function.

        Returns:
            The result of the wrapped function, with MLflow logging side effects.
        """
        context = _get_context(args, kwargs)
        if context and "inference" in context.job_name:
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

        return _handle_execution_output(result=result, context=context, save_logic=save_logic)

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
        """Extracts the context and processes the asset result.

        Args:
            *args: Positional arguments for the wrapped function.
            **kwargs: Keyword arguments for the wrapped function.

        Returns:
            The result of the wrapped function, with MLflow logging side effects.
        """
        context = _get_context(args, kwargs)
        if context and "inference" in context.job_name:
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

        return _handle_execution_output(result=result, context=context, save_logic=save_logic)

    return wrapper


def _get_context(args: tuple, kwargs: dict) -> AssetExecutionContext | OpExecutionContext | None:
    """Extracts the Dagster execution context from arguments.

    Iterates through positional arguments to find an instance of AssetExecutionContext
    or OpExecutionContext. If not found, checks keyword arguments for 'context'.

    Args:
        args (tuple): Positional arguments passed to the decorated function.
        kwargs (dict): Keyword arguments passed to the decorated function.

    Returns:
        AssetExecutionContext | OpExecutionContext: The execution context if found, else None.
    """
    context = next(
        (arg for arg in args if isinstance(arg, (AssetExecutionContext, OpExecutionContext))),
        None,
    )
    if not context:
        context = kwargs.get("context")
    return context


def _save_artifact(
    context: AssetExecutionContext | OpExecutionContext | None,
    obj: Any,
    name: str,
    save_func: Callable,
) -> None:
    """Executes the provided saving function with error handling and logging.

    Args:
        context: The Dagster execution context for logging and resource access.
        obj (Any): The object/artifact to be saved.
        name (str): The name identifier for the artifact (used for logging).
        save_func (Callable): The function responsible for the actual saving logic
            (e.g., save_config_to_run).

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


def _handle_execution_output(
    result: Any,
    context: AssetExecutionContext | OpExecutionContext | None,
    save_logic: Callable,
) -> Any:
    """Handles the result of the asset/op execution, supporting both generators and direct returns.

    If the result is a generator (yield), it iterates through events, applies the save logic
    to Output objects, and yields the events back.
    If the result is a direct return value, it applies the save logic using the asset/op name
    and returns the value.

    Args:
        result (Any): The return value of the decorated asset/op function.
        context: The execution context (AssetExecutionContext or OpExecutionContext).
        save_logic (Callable): A callback function (obj, name) -> None that contains the
            specific saving criteria and logic for the decorator.

    Returns:
        Any: A generator yielding events (if input was a generator) or the original return value.
    """

    # Case A: Generator (yield)
    if inspect.isgenerator(result):

        def generator_wrapper():
            """Wraps the generator to apply save logic on Output events.

            Yields:
                The original events from the generator, after applying save logic to Outputs.
            """
            for event in result:
                if isinstance(event, Output):
                    # Default to "result" if output_name is None
                    output_name = event.output_name or "result"
                    save_logic(obj=event.value, name=output_name)
                yield event

        return generator_wrapper()

    # Case B: Direct Return
    else:
        # Check if result is a tuple/list of Output objects
        if isinstance(result, (tuple, list)) and all(isinstance(item, Output) for item in result):
            # Handle tuple/list of Outputs - save each one individually
            for event in result:
                output_name = event.output_name or "result"
                save_logic(obj=event.value, name=output_name)
            return result

        # Handle single value return
        if context:
            # AssetExecutionContext has asset_key, OpExecutionContext uses op_def.name
            if isinstance(context, AssetExecutionContext):
                name = context.asset_key.path[-1]
            else:
                name = context.op_def.name
            save_logic(obj=result, name=name)
        return result
