ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# The CPU build of PyTorch. The default Linux build adds gigabytes of
# GPU libraries.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install torch --index-url "${TORCH_INDEX}"

COPY requirements.txt requirements-agents.txt ./
RUN pip install -r requirements.txt -r requirements-agents.txt

RUN useradd --uid 10001 --create-home app \
    && mkdir -p /app/data /models \
    && chown app:app /app/data /models

# Owned by root, so the running app can't change its own code.
COPY . .

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD \
    ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["python", "-m", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
