install:
	poerty install --with dev,ml_cuda

install_macos:
	poetry install --without ml_cuda --with ml_macOS,dev

test:
	poetry run pytest ./tests
