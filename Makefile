.PHONY: clean
.PHONY: all
.PHONY: test

install:
	uv sync --frozen --extra ml-cpu --group dev --group azure

install_cuda:
	uv sync --frozen --extra ml-cuda --group dev --group azure

test:
	uv run pytest ./tests

pre-commit:
	uv run pre-commit run

pre-commit_all:
	uv run pre-commit run -a

# Format and checking the quality of your code
qc:
	uv run ruff format
	uv run ruff check

# Format and fix quality errors where possible
qc_fix:
	uv run ruff format
	uv run ruff check --fix

# Start local UIs for Dagster and MLflow
dagster_ui:
	uv run dagster dev -f flowanalyzer/definitions.py

mlflow_ui:
	uv run mlflow ui
