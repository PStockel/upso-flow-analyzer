FROM python:3.12-slim-bookworm AS python-base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYSETUP_PATH="/code" \
    VENV_PATH="/code/.venv"

ENV PATH="$VENV_PATH/bin:$PATH"
ENV UV_PYTHON_DOWNLOADS=0

FROM python-base AS builder-base

RUN apt-get update \
    && apt-get install --no-install-recommends -y \
    curl \
    build-essential \
    libcurl4-openssl-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

WORKDIR $PYSETUP_PATH

COPY README.md uv.lock pyproject.toml ./

RUN --mount=from=ghcr.io/astral-sh/uv,source=/uv,target=/bin/uv \
    --mount=type=secret,id=UV_INDEX_AZ_SLID_PASSWORD \
    export UV_INDEX_AZ_SLID_USERNAME="user" && \
    export UV_INDEX_AZ_SLID_PASSWORD=$(cat /run/secrets/UV_INDEX_AZ_SLID_PASSWORD) && \
    uv sync --frozen --no-install-project --extra ml-cpu --group azure --group dagster-k8s

COPY ./flowanalyzer ./flowanalyzer/

RUN --mount=from=ghcr.io/astral-sh/uv,source=/uv,target=/bin/uv \
    --mount=type=secret,id=UV_INDEX_AZ_SLID_PASSWORD \
    export UV_INDEX_AZ_SLID_USERNAME="user" && \
    export UV_INDEX_AZ_SLID_PASSWORD=$(cat /run/secrets/UV_INDEX_AZ_SLID_PASSWORD) && \
    uv sync --frozen --extra ml-cpu --group azure --group dagster-k8s


FROM python:3.12-slim-bookworm AS production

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
COPY uv.lock pyproject.toml ./

CMD [ "dagster", "api", "grpc", "-h", "0.0.0.0", "-p", "3030", "--python-file", "./flowanalyzer/definitions.py" ]
