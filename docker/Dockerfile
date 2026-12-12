FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=0 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md ./
COPY src/ ./src/
RUN uv sync --frozen --no-dev --no-editable \
    && find /opt/venv -type d \( -name "tests" -o -name "test" -o -name "__pycache__" \) -prune -exec rm -rf {} + \
    && rm -rf \
        /opt/venv/lib/python3.12/site-packages/pyarrow/include \
        /opt/venv/lib/python3.12/site-packages/pyarrow/*.a \
        /opt/venv/lib/python3.12/site-packages/pyarrow/libarrow_flight* \
        /opt/venv/lib/python3.12/site-packages/pyarrow/_flight* \
        /opt/venv/lib/python3.12/site-packages/scipy/optimize \
        /opt/venv/lib/python3.12/site-packages/scipy/interpolate \
        /opt/venv/lib/python3.12/site-packages/scipy/signal \
        /opt/venv/lib/python3.12/site-packages/scipy/integrate \
        /opt/venv/lib/python3.12/site-packages/scipy/fft \
        /opt/venv/lib/python3.12/site-packages/scipy/stats \
        /opt/venv/lib/python3.12/site-packages/scipy/spatial \
        /opt/venv/lib/python3.12/site-packages/scipy/ndimage \
        /opt/venv/lib/python3.12/site-packages/scipy/io


FROM python:3.12-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash appuser

WORKDIR /app
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/artifacts/champion \
    DATA_DIR=/app/data/processed \
    LOG_DIR=/app/logs \
    INSPECTFIRST_CONFIG=/app/configs/config.yaml

COPY --from=builder /opt/venv /opt/venv
COPY configs/ ./configs/
COPY artifacts/champion/ ./artifacts/champion/

RUN mkdir -p /app/data /app/logs && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "inspectfirst.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
