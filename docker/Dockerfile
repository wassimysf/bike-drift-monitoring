# One image for every Python service of the stack (trainer, api, monitor, replay,
# dashboard, mlflow). One image = one set of pinned dependencies = no skew between
# the code that trains the model and the code that serves and monitors it.
ARG PYTHON_IMAGE=python:3.13-slim
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    BIKEMON_ROOT=/app \
    PYTHONPATH=/app/src:/app \
    MLFLOW_DISABLE_TELEMETRY=true \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    DO_NOT_TRACK=true

WORKDIR /app
RUN mkdir -p /tmp /home && chmod 1777 /tmp

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src
COPY service ./service
COPY scripts ./scripts
COPY dashboard ./dashboard
COPY data/raw ./data/raw

# Run as an unprivileged user (UID matches the usual first Linux user so that
# bind-mounted ./reports and ./artifacts stay writable from the host).
ARG APP_UID=1000
RUN (getent passwd ${APP_UID} >/dev/null || useradd --uid ${APP_UID} --create-home app) \
    && mkdir -p /app/artifacts /app/reports /app/docs/figures /mlflow \
    && chown -R ${APP_UID}:${APP_UID} /app /mlflow
USER ${APP_UID}

CMD ["python", "-m", "bikemon.batch", "--help"]
