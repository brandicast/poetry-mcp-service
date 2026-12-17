FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    POETRY_LITE_DIR=/app/data/poetry_lite \
    POETRY_MODEL_DIR=/app/models/bge-small-zh-v1.5 \
    POETRY_ONNX_THREADS=2 \
    MCP_HOST=0.0.0.0 \
    MCP_PORT=7001 \
    MCP_TRANSPORT=streamable-http

WORKDIR /app

COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

COPY src/__init__.py \
     src/embedder.py \
     src/lite_store.py \
     src/mcp_config.py \
     src/poetry_service.py \
     src/mcp_server.py \
     /app/src/

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/poetry_lite /app/models/bge-small-zh-v1.5 \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 7001

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7001/health', timeout=3)"

CMD ["python", "src/mcp_server.py"]
