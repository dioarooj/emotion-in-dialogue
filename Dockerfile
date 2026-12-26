# Emotion classifier API: ONNX TextCNN on onnxruntime (CPU), no PyTorch (about 420 MB image).
#   docker build -t emotion-api .
#   docker run -p 8000:8000 emotion-api
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    ORT_THREADS=1 MONITOR_WINDOW=250
WORKDIR /app
COPY serve/requirements.txt serve/requirements.txt
RUN pip install -r serve/requirements.txt
COPY serve/__init__.py serve/app.py serve/ab.py serve/monitor.py serve/textproc.py serve/
COPY serve/model serve/model

RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
# One worker per container; scale with replicas (several workers per container added ~40 ms per request in our load test).
CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
