.PHONY: clean
.PHONY: all
.PHONY: test

install:
	poerty install --with dev

test:
	poetry run pytest ./tests

pre-commit:
	pre-commit run

pre-commit_all:
	pre-commit run -a

# Checking the quality of your code
qc:
	ruff check

qc_fix:
	ruff check --fix
