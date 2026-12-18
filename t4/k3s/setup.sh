
#!/bin/bash

set -e

echo "Install K3s "
curl -sfL https://get.k3s.io | sh -

echo "Set K3s kubeconfig permissions"
sudo chmod 600 /etc/rancher/k3s/k3s.yaml

export KUBECONFIG=/etc/rancher/k3s/k3s.yaml

echo "Install Helm"
curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash

echo "Move to project root"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_DIR"

echo "Build asr Docker image"
docker compose build asr

echo "Import model server image into K3s"
docker save t2-model-server:latest | sudo k3s ctr images import -

if [ ! -f .env ]; then
    echo "ERROR: .env file not found!"
    exit 1
fi


set -a
source .env
set +a

kubectl create secret generic silo-credentials \
  --from-literal=username="$MINIO_ROOT_USER" \
  --from-literal=password="$MINIO_ROOT_PASSWORD" \
  --dry-run=client -o yaml | kubectl apply -f -

kubectl apply -f k3s/app.yaml
kubectl get pods

