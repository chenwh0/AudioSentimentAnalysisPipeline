
#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="$PROJECT_DIR/.env"

CONFIGMAP_NAME="milestone2-config"
SECRET_NAME="silo-credentials"

NAMESPACE="default"

if [[ ! -f "$ENV_FILE" ]]; then
    echo "ERROR: .env file not found: $ENV_FILE"
    exit 1
fi

echo "Loading configuration from .env..."

# Temporary file for non-secret environment variables
TEMP_ENV="$(mktemp)"
trap 'rm -f "$TEMP_ENV"' EXIT

# Exclude MinIO credentials from ConfigMap
grep -Ev '^[[:space:]]*(MINIO_ROOT_USER|MINIO_ROOT_PASSWORD)=' \
    "$ENV_FILE" > "$TEMP_ENV" || true

echo "Updating ConfigMap..."

kubectl create configmap "$CONFIGMAP_NAME" \
    --from-env-file="$TEMP_ENV" \
    --namespace="$NAMESPACE" \
    --dry-run=client -o yaml | kubectl apply -f -

# Read MinIO credentials
MINIO_USER="$(grep '^MINIO_ROOT_USER=' "$ENV_FILE" | tail -n 1 | cut -d '=' -f2- | tr -d '\r' || true)"
MINIO_PASSWORD="$(grep '^MINIO_ROOT_PASSWORD=' "$ENV_FILE" | tail -n 1 | cut -d '=' -f2- | tr -d '\r' || true)"

if [[ -z "$MINIO_USER" || -z "$MINIO_PASSWORD" ]]; then
    echo "ERROR: MINIO_ROOT_USER or MINIO_ROOT_PASSWORD missing in .env"
    exit 1
fi

echo "Updating Kubernetes Secret..."

kubectl create secret generic "$SECRET_NAME" \
    --from-literal=username="$MINIO_USER" \
    --from-literal=password="$MINIO_PASSWORD" \
    --namespace="$NAMESPACE" \
    --dry-run=client -o yaml | kubectl apply -f -

echo "Restarting deployments..."

kubectl rollout restart deployment/asr -n "$NAMESPACE"
kubectl rollout restart deployment/sentiment -n "$NAMESPACE"

echo "Waiting for deployments..."

kubectl rollout status deployment/asr -n "$NAMESPACE"
kubectl rollout status deployment/sentiment -n "$NAMESPACE"

echo "=================================="
echo " Kubernetes configuration updated"
echo "=================================="
