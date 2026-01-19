.PHONY: clean
.PHONY: all
.PHONY: test
.PHONY: pc

install:
	uv sync --frozen --extra ml-cpu --group dev --group azure

install_cuda:
	uv sync --frozen --extra ml-cuda --group dev --group azure

test:
	uv run pytest ./tests

pre-commit:
	uv run pre-commit run -a

pc: pre-commit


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

download_raw:
	uv run scripts/download_raw_data.py 2025-12-16 \
		--source az://iothub/rofm-n01-0012/wf/Harbour_EM71_Doppler \
		--dest ./data/raw_data \
		--max-files 4

download_emlichheim_results:
	uv run scripts/download_raw_data.py 2025-12-16 \
		--source az://results/rofm-n01-0012/Harbour_EM71_Doppler/71_job_exp_emlichheim_inference/flows \
		--dest ./data/az/results \
		--extension .parquet \
		--max-files 4

emlichheim_fitting::
	dagster job execute -m flowanalyzer.definitions -j 70_job_exp_emlichheim_fitting --config ./configs/jobs/emlichheim/70_job_exp_emlichheim_fitting.yaml

emlichheim_inference:
	dagster job execute -m flowanalyzer.definitions -j 71_job_exp_emlichheim_inference --config ./configs/jobs/emlichheim/71_job_exp_emlichheim_inference.yaml
