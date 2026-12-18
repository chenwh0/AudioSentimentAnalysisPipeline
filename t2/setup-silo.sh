#!/bin/bash
set -e

# Configure Silo alias
mcli alias set silo http://localhost:9000 \
    "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD"

# Create model registry bucket if it doesn't exist
mcli mb --ignore-existing silo/model-registry

echo "Silo model registry is ready."
