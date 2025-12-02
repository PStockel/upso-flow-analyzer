.PHONY: clean
.PHONY: all
.PHONY: test

install:
	poetry install --with dev,ml-cuda

test:
	poetry run pytest ./tests

pre-commit:
	pre-commit run

pre-commit_all:
	pre-commit run -a

# Format and checking the quality of your code
qc:
	ruff format
	ruff check

# Format and fix quality errors where possible
qc_fix:
	ruff format
	ruff check --fix
