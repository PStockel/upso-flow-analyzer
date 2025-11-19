FROM python:3.12-slim AS python-base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=off \
    PIP_DISABLE_PIP_VERSION_CHECK=on \
    PIP_DEFAULT_TIMEOUT=100 \
    POETRY_VERSION=2.1.2  \
    POETRY_HOME="/opt/poetry" \
    POETRY_VIRTUALENVS_IN_PROJECT=true \
    POETRY_NO_INTERACTION=1 \
    PYSETUP_PATH="/code" \
    VENV_PATH="/code/.venv"

ENV PATH="$POETRY_HOME/bin:$VENV_PATH/bin:$PATH"

FROM python-base AS builder-base
RUN apt-get update \
    && apt-get install --no-install-recommends -y \
    curl \
    build-essential \
    libcurl4-openssl-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

RUN curl -sSL https://install.python-poetry.org | python3 - && \
    poetry config virtualenvs.in-project true

WORKDIR $PYSETUP_PATH

COPY README.md poetry.lock pyproject.toml ./

RUN --mount=type=secret,id=POETRY_HTTP_BASIC_AZ_SLID_USERNAME \
    --mount=type=secret,id=POETRY_HTTP_BASIC_AZ_SLID_PASSWORD \
    export POETRY_HTTP_BASIC_AZ_SLID_USERNAME=$(cat /run/secrets/POETRY_HTTP_BASIC_AZ_SLID_USERNAME) && \
    export POETRY_HTTP_BASIC_AZ_SLID_PASSWORD=$(cat /run/secrets/POETRY_HTTP_BASIC_AZ_SLID_PASSWORD) && \
    poetry install --with azure,dagster-k8s,ml-cpu --no-root --without dev --no-interaction --no-ansi && \
    find $VENV_PATH -name "*.pyc" -delete && \
    find $VENV_PATH -name "__pycache__" -delete

COPY ./flowanalyzer ./flowanalyzer/
RUN --mount=type=secret,id=POETRY_HTTP_BASIC_AZ_SLID_USERNAME \
    --mount=type=secret,id=POETRY_HTTP_BASIC_AZ_SLID_PASSWORD \
    export POETRY_HTTP_BASIC_AZ_SLID_USERNAME=$(cat /run/secrets/POETRY_HTTP_BASIC_AZ_SLID_USERNAME) && \
    export POETRY_HTTP_BASIC_AZ_SLID_PASSWORD=$(cat /run/secrets/POETRY_HTTP_BASIC_AZ_SLID_PASSWORD) && \
    poetry install --with azure,dagster-k8s,ml-cpu --without dev --no-interaction --no-ansi && \
    find $VENV_PATH -name "*.pyc" -delete && \
    find $VENV_PATH -name "__pycache__" -delete

FROM python:3.12-slim AS production

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYSETUP_PATH="/code" \
    VENV_PATH="/code/.venv"

ENV PATH="$VENV_PATH/bin:$PATH"

WORKDIR $PYSETUP_PATH

RUN apt-get update \
    && apt-get install --no-install-recommends -y \
    git \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

COPY --from=builder-base $VENV_PATH $VENV_PATH

COPY ./flowanalyzer ./flowanalyzer/
COPY poetry.lock pyproject.toml ./

CMD [ "dagster", "api", "grpc", "-h", "0.0.0.0", "-p", "3030", "--python-file", "./flowanalyzer/definitions.py" ]
