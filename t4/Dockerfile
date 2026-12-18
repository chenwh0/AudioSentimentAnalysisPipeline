# Kubernetes/T4 stage model server Dockerfile (matches t4/k3s/app.yaml & t3/server.py).
# Build from the Milestone2 repository root:
#   docker build -f t4/Dockerfile -t t2-model-server:latest .
#   docker save t2-model-server:latest | sudo k3s ctr images import -
#
# Runtime stage & variant selection are controlled via environment variables
# (SERVICE_TYPE=asr|sentiment, ASR_MODEL_VARIANT, SENTIMENT_MODEL_VARIANT)
# configured in t4/k3s/app.yaml without rebuilding the image.

FROM python:3.11-slim

ARG SERVICE_TYPE=asr

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    SERVICE_TYPE=${SERVICE_TYPE} \
    GRPC_PORT=50051 \
    METRICS_PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch to match VM CPU profiling and K3s manifests
RUN pip install --no-cache-dir torch==2.5.1 \
    --index-url https://download.pytorch.org/whl/cpu

# Install gRPC, Prometheus, MinIO, ONNX Runtime, and Hugging Face dependencies
COPY t3/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -r requirements.txt

COPY t3/server.py ./server.py

EXPOSE 50051 8000

CMD ["python", "server.py"]
