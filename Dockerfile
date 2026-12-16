# syntax=docker/dockerfile:1
ARG PYTHON_IMAGE=python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
FROM ${PYTHON_IMAGE} AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /build
COPY requirements.txt .
RUN pip wheel --wheel-dir /wheels -r requirements.txt

FROM ${PYTHON_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8502 \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app

COPY requirements.txt .
RUN --mount=type=bind,from=builder,source=/wheels,target=/wheels \
    pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt \
    && groupadd --system app \
    && useradd --system --gid app --create-home app \
    && install -d -o app -g app /app/data \
    && ln -s /input/github.db /app/data/github.db

COPY --chown=app:app app.py ./
COPY --chown=app:app src ./src
COPY scripts/docker-start.sh /usr/local/bin/sna-start
# Normalize line endings for builds from a Windows checkout.
RUN sed -i 's/\r$//' /usr/local/bin/sna-start && chmod 755 /usr/local/bin/sna-start

USER app
EXPOSE 8502
HEALTHCHECK --interval=10s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "from pathlib import Path; from urllib.request import urlopen; import os; assert Path('data/analysis/summary.json').is_file(); urlopen('http://127.0.0.1:' + os.environ['STREAMLIT_SERVER_PORT'] + '/_stcore/health', timeout=3).close()"]

CMD ["/usr/local/bin/sna-start"]
