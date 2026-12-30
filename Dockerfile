FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000 \
    POKA_MODEL_CACHE=/data/models

WORKDIR /app

# Install the CPU-only PyTorch build first so stable-baselines3 does not pull
# multi-gigabyte CUDA wheels into the image. PPO inference works on CPU.
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements.txt

COPY kadi ./kadi
COPY web ./web

RUN useradd --create-home --uid 1000 poka \
    && mkdir -p /data/models \
    && chown -R poka:poka /app /data/models

USER poka

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/api/health', timeout=4).read()" || exit 1

CMD ["sh", "-c", "exec python web/server.py --host 0.0.0.0 --port \"${PORT:-8000}\" --cache-dir \"${POKA_MODEL_CACHE:-/data/models}\""]
