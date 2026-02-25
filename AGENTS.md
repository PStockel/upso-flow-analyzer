# AGENTS.md - Coding Agent Guidelines

## Overview

This is the **upso-flow-analyzer** repository for the Flow Fingerprint Algorithm Development of the Upstream Optimization Project. This guide provides essential information for AI coding agents operating in this codebase.

**Language**: Python 3.13+\
**Package Manager**: uv\
**Key Frameworks**: Dagster (workflows), MLflow (experiment tracking), PyTorch (ML models)

For specialized guidance, refer to:

- [Python Software Engineer Agent](.github/agents/python-software-engineer.agent.md)
- [Dagster Expert Agent](.github/agents/dagster_expert.agent.md)
- [PR Review Guidelines](docs/PR_REVIEW_GUIDELINES.md)

______________________________________________________________________

## Quick Reference Commands

### Installation

```bash
make install                    # CPU version
make install_cuda              # CUDA version (Linux)
```

### Testing

```bash
make test                                          # Run all tests
uv run pytest tests/unit/path/to/test_file.py     # Run single test file
uv run pytest tests/unit/path/test_file.py::test_name  # Run specific test
uv run pytest ./tests --cov=flowanalyzer          # With coverage
```

### Linting and Formatting

Use pre-commit hooks for linting and formatting.

### Development Tools

```bash
make dagster_ui                # Start Dagster UI (localhost:3000)
make mlflow_ui                 # Start MLflow UI (localhost:5000)
```

______________________________________________________________________

## Workflow

When implementing features or fixing bugs, follow this workflow:

1. **Requirement Gathering**: Understand the task requirements and context
1. **Code Generation**: Write code following the style guidelines below
1. **Testing**: Write and run unit tests to verify functionality
1. **Check Related Tests**: Identify and run relevant existing tests
1. **Best Practices Verification**: Ensure adherence to project conventions
1. **Style Compliance**: Run `uv run pre-commit run --all-files` before committing

______________________________________________________________________

## Code Style Guidelines

### Imports

**Use absolute imports only. Organize in 3 groups, alphabetically sorted:**

```python
# 1. Standard library
import io
import logging
from pathlib import Path
from typing import BinaryIO

# 2. Third-party
import numpy as np
import polars as pl
from pydantic import BaseModel

# 3. Local (absolute paths)
from flowanalyzer.data.configs import CleaningConfig
from flowanalyzer.datastorage.datastoragebase import DataStorage
```

### Type Hints

**Use modern Python 3.13+ syntax everywhere:**

```python
def process(path: str | Path, logger: logging.Logger | None = None) -> dict[str, float]:
    """Type hints on all functions and class attributes."""
    ...
```

**Best Practices:**

- ✅ **DO**: Use precise union types for optional parameters

  - Example: `preprocessing_params: CrossCorrPreprocessing | GramSchmidtPreprocessing | None`
  - Pattern from 9a99e687→d6172688: Changed generic `object` to specific types

- ✅ **DO**: Add type hints to variable assignments when type is not obvious

  - Example: `preprocessing_params: CrossCorrPreprocessing = load_parameters_from_run(...)`

### Clean Code Principles

- **Single Responsibility**: Each function/class should have one clear purpose
- **Descriptive Naming**: Use clear, descriptive names; avoid abbreviations
- **Meaningful Comments**: Comment only where necessary to explain "why", not "what"
  - ❌ **DON'T**: Remove unnecessary comments that explain obvious code (e.g., `# 1. Load data`, `# 2. Load models`)
  - Pattern from 9a99e687→d6172688: Code structure should be self-explanatory through descriptive function names
- **Consistent Formatting**: Follow PEP 8 guidelines (ruff enforces this)
- **DRY Principle**: Consolidate duplicate code - prefer reusability over specialization
  - ✅ **DO**: Use consistent parameter naming across related functions
  - ❌ **DON'T**: Create specialized versions when general functions can be reused
  - Pattern from 9a99e687→d6172688: Consolidated training/inference ops (86-line reduction)

### Error Handling

**Always preserve exception chains with `from error`:**

```python
try:
    df = pl.read_delta(path)
except (TableNotFoundError, FileNotFoundError) as error:
    raise FileNotFoundError(f"Table not found at: {path}") from error
```

**Additional Patterns:**

- ✅ **DO**: Use simple try/except blocks instead of complex fallback logic

  - Pattern from 10ef73e4→0e6088ff: Replaced complex fallback with straightforward exception handling

- ✅ **DO**: Handle property access errors gracefully when properties may not be available

  - Example: Dagster context properties during direct op invocation in tests (see Dagster Expert Agent for details)

______________________________________________________________________

## Dagster-Specific Conventions

See [Dagster Expert Agent](.github/agents/dagster_expert.agent.md) for details when you are
working with Dagster jobs, assets, sensors and pipelines.

## Catalog Conventions

For catalog structure (see `flowanalyzer/utils/catalog.py`):

**IMPORTANT**: Table names are ALWAYS singular.

✅ **Correct**: `user`, `sensor`, `measurement`\
❌ **Wrong**: `users`, `sensors`, `measurements`

______________________________________________________________________

## Testing Best Practices

See [Python Software Engineer Agent](.github/agents/python-software-engineer.agent.md) for details.

- **Use pytest** as the testing framework
- **Write unit tests** for all new functionality using pytest
- **Functional tests preferred** over class-based tests
- **Use fixtures** for setup/teardown to avoid redundancy
- **Use Parametrization** for testing multiple scenarios
- **Human readability** over complexity - don't overcomplicate tests
- **Ensure tests pass** before committing
- **Run relevant tests** when modifying existing code

Example test structure:

```python
def test_process_sensor_data():
    """Test sensor data processing with valid input."""
    # Arrange
    sensor_data = create_test_sensor_data()

    # Act
    result = process_sensor_data(sensor_data)

    # Assert
    assert result is not None
    assert len(result) == expected_length
```

______________________________________________________________________

## Project Structure

```
flowanalyzer/           # Main package - all production code
├── autocalibration/    # Flow fingerprint autocalibration
├── data/               # Data models and loaders
├── datastorage/        # Storage abstraction (local, Azure)
├── fingerprint/        # Fingerprint creation and processing
├── model/              # ML models (autoencoders, ResNet, ViT)
├── utils/              # Utility functions (including catalog.py)
└── ...

tests/                  # Pytest-based tests
├── unit/               # Unit tests (mirror flowanalyzer structure)
└── integration/        # Integration tests

sandbox/                # Experimental code (excluded from pre-commit)
docs/                   # Documentation (Markdown)
configs/                # Configuration files (YAML)
```

**Note**: Move stable code from `sandbox/` to `flowanalyzer/` to prevent duplication.

______________________________________________________________________

## Commit Guidelines

**Format**: `<type>(<scope>): <description>`

**Types**: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `style`, `chore`, `build`, `ci`

**Examples**:

```
feat(fingerprint): add ResNet-based autoencoder
fix(datastorage): resolve Azure timeout issue
test(validation): add array equality checks
```

**Rules**:

- Use imperative mood: "add feature" not "added feature"
- No WIP commits - keep history clean
- One logical change per commit

See [COMMIT_GUIDELINES.md](docs/COMMIT_GUIDELINES.md) for detailed commit conventions.

## Best Practices Summary

1. ✅ Use **uv** to manage dependencies
1. ✅ Write **unit tests** for all new functions
1. ✅ Use **type hints** everywhere
1. ✅ Add **Google-style docstrings**
1. ✅ **Preserve exception context** with `from error`
1. ✅ Follow **PEP 8** guidelines
1. ✅ Run pre-commit before committing
1. ✅ Use **descriptive names** - avoid abbreviations
1. ✅ Keep functions **focused** - single responsibility
1. ✅ Document with **meaningful comments** (only where necessary)
