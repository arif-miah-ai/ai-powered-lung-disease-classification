FROM python:3.13-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 CUDA_VISIBLE_DEVICES=-1 \
    TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-api*.txt ./
RUN pip install --upgrade pip && pip install -r requirements-api.txt
COPY core ./core
COPY api ./api
COPY models ./models
COPY reports/test_metrics.json ./reports/test_metrics.json
RUN useradd -m -u 10001 appuser && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
CMD ["sh","-c","exec python -m uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
