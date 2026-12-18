
#!/bin/bash
set -e

STAGE=$1
REPLICAS=$2

if [[ "$STAGE" != "asr" && "$STAGE" != "sentiment" ]]; then
  echo "Usage: ./scripts/scale.sh {asr|sentiment} REPLICAS"
  exit 1
fi

if ! [[ "$REPLICAS" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: REPLICAS must be a positive integer"
  exit 1
fi

kubectl scale deployment/"$STAGE" --replicas="$REPLICAS"

kubectl rollout status deployment/"$STAGE"

kubectl get pods -l app="$STAGE"
