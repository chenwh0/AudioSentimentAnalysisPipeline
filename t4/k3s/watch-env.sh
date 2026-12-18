#!/usr/bin/env bash
set -euo pipefail

K3S_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$K3S_DIR/../.." && pwd)"

ENV_FILE="$PROJECT_DIR/.env"
UPDATE_SCRIPT="$K3S_DIR/update-k3s-config.sh"

if ! command -v inotifywait >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y inotify-tools
fi

echo "Watching $ENV_FILE for changes..."

while true; do
    inotifywait -q -e close_write,moved_to "$PROJECT_DIR" \
        --include '^\.env$' >/dev/null

    echo ".env changed. Updating Kubernetes..."

    "$UPDATE_SCRIPT" || echo "Update failed."
done
