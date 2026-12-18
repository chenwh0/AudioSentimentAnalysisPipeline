#!/usr/bin/env bash

set -Eeuo pipefail

ROOT="$(pwd)"
ENV_FILE="$ROOT/.env"
PROFILER="$ROOT/t6/t6_profiler.py"
POOL="$ROOT/load_pool/load_pool_ordered.parquet"

OUT="$ROOT/t6/profiles"
LOG_DIR="$OUT/logs"
RESULT_DIR="$OUT/results"
CACHE_DIR="$OUT/cache"
mkdir -p "$LOG_DIR" "$RESULT_DIR" "$CACHE_DIR"

# ASR variants
ASR_VARIANTS=(
    "s2t-small-librispeech"
    "avent-iq-whisper"
    "whisper-tiny"
    "whisper-tiny-onnx"
)

# sentiment variants
SENTIMENT_VARIANTS=(
    "cardiffnlp"
    "tabularisai"
    "siebert"
    "distilbert"
)

# Resource configurations
CORES=(1 2 4 8)

# Required batch sizes
BATCHES=(1 4 8)

# Request rates to investigate
RATES="0.05,0.1,0.15,0.2"

# Duration PER RATE, in seconds
DURATION=120

# Concurrent client workers
WORKERS=64

# RPC timeout
TIMEOUT=300

# Your calibrated SLA
SLO_MS=55111.72

# Use one fixed ASR variant to generate cached transcripts
CACHE_ASR_VARIANT="s2t-small-librispeech"

# CONTAINERS
ASR_CONTAINER="asr-server"
SENTIMENT_CONTAINER="sentiment-server"

# BACKUP ENVIRONMENT
if [[ ! -f "$ENV_FILE" ]]; then
    echo "ERROR: .env not found"
    exit 1
fi

ENV_BACKUP="$(mktemp)"
cp "$ENV_FILE" "$ENV_BACKUP"

cleanup() {
    echo ""
    echo "Restoring original .env configuration..."

    cp "$ENV_BACKUP" "$ENV_FILE"

    echo "Recreating original services..."

    docker compose up -d --force-recreate asr sentiment || true

    rm -f "$ENV_BACKUP"

    echo "Original environment configuration restored."
}

trap cleanup EXIT

trap 'exit 130' INT
trap 'exit 143' TERM

# UPDATE .ENV
set_env() {
    local KEY="$1"
    local VALUE="$2"

    python3 - "$ENV_FILE" "$KEY" "$VALUE" <<'PY'
import sys

path, key, value = sys.argv[1:]

with open(path, "r") as f:
    lines = f.readlines()

found = False
output = []

for line in lines:
    if line.startswith(key + "="):
        output.append(f"{key}={value}\n")
        found = True
    else:
        output.append(line)

if not found:
    output.append(f"{key}={value}\n")

with open(path, "w") as f:
    f.writelines(output)
PY
}

# WAIT FOR MODEL SERVER
wait_ready() {
    local CONTAINER="$1"

    echo "Waiting for $CONTAINER..."

    for i in $(seq 1 90); do

        if docker logs "$CONTAINER" 2>&1 | grep -q "service ready"; then
            echo "$CONTAINER is ready."
            return 0
        fi

        sleep 2
    done

    echo "ERROR: $CONTAINER failed to become ready."
    docker logs --tail 100 "$CONTAINER"
    return 1
}


configure_service() {

    local SERVICE="$1"
    local CONTAINER="$2"
    local VARIANT_KEY="$3"
    local VARIANT="$4"
    local CORES_VALUE="$5"
    local BATCH="$6"

    echo ""
    echo "Configuring $SERVICE"
    echo "Variant: $VARIANT"
    echo "CPU cores: $CORES_VALUE"
    echo "Batch size: $BATCH"

    set_env "$VARIANT_KEY" "$VARIANT"
    set_env "BATCH_SIZE" "$BATCH"

    docker compose up -d --force-recreate "$SERVICE"

    wait_ready "$CONTAINER"

    # Apply actual Docker CPU limit
    docker update --cpus "$CORES_VALUE" "$CONTAINER"

    # Verify actual resource allocation
    docker inspect "$CONTAINER" \
        --format 'Actual NanoCPUs={{.HostConfig.NanoCpus}}'

    echo "Configuration complete."
}

# RUN ONE PROFILE
run_profiler() {

    local STAGE="$1"
    local VARIANT="$2"
    local BATCH="$3"
    local CORES_VALUE="$4"
    local CACHE="$5"
    local ADDRESS="$6"

    local PROFILE_DIR="$RESULT_DIR/$STAGE/$VARIANT/b${BATCH}/c${CORES_VALUE}"

    mkdir -p "$PROFILE_DIR"

    local LOG_FILE="$LOG_DIR/${STAGE}_${VARIANT}_b${BATCH}_c${CORES_VALUE}.log"

    echo ""
    echo "RUNNING T6 PROFILE"
    echo "Stage: $STAGE"
    echo "Variant: $VARIANT"
    echo "Batch: $BATCH"
    echo "Cores: $CORES_VALUE"
    echo "Rates: $RATES"
    echo "Duration: $DURATION"

    local CMD=(
        python "$PROFILER"
        --stage "$STAGE"
        --variant "$VARIANT"
        --address "$ADDRESS"
        --batch-size "$BATCH"
        --replicas 1
        --cores "$CORES_VALUE"
        --rates "$RATES"
        --duration "$DURATION"
        --workers "$WORKERS"
        --timeout "$TIMEOUT"
        --slo-ms "$SLO_MS"
        --output-dir "$EXPERIMENT_DIR"
    )

    if [[ "$STAGE" == "sentiment" ]]; then
        CMD+=(--cache "$CACHE")
    fi

    "${CMD[@]}" 2>&1 | tee "$LOG_FILE"

    echo "Experiment completed: $STAGE / $VARIANT / B$BATCH / C$CORES_VALUE"
}

# PREPARE ASR CACHE FOR SENTIMENT
prepare_cache() {

    local CACHE="$CACHE_DIR/asr_transcripts.json"

    echo ""
    echo "PREPARING SENTIMENT INPUT CACHE"
    echo "ASR variant: $CACHE_ASR_VARIANT"

    set_env "ASR_MODEL_VARIANT" "$CACHE_ASR_VARIANT"
    set_env "BATCH_SIZE" "8"

    docker compose up -d --force-recreate asr

    wait_ready "$ASR_CONTAINER"

    docker update --cpus 8 "$ASR_CONTAINER"

    python "$PROFILER" \
        --stage asr \
        --variant "$CACHE_ASR_VARIANT" \
        --address localhost:50051 \
        --pool "$POOL" \
        --cache "$CACHE" \
        --prepare-cache \
        --timeout "$TIMEOUT" \
        2>&1 | tee "$LOG_DIR/prepare_asr_cache.log"

    if [[ ! -s "$CACHE" ]]; then
        echo "ERROR: ASR cache was not created."
        exit 1
    fi

    echo "ASR cache successfully created."
    echo "Cache: $CACHE"

}

echo "START T6 PROFILING EXPERIMENTS"
echo "Output directory: $OUT"
echo "ASR variants: ${#ASR_VARIANTS[@]}"
echo "Sentiment variants: ${#SENTIMENT_VARIANTS[@]}"
echo "CPU configurations: ${#CORES[@]}"
echo "Batch sizes: ${#BATCHES[@]}"
echo "Rates: $RATES"
echo "Duration per rate: $DURATION seconds"
echo ""
echo ""
echo "1. ASR"

for VARIANT in "${ASR_VARIANTS[@]}"; do

    for CORE in "${CORES[@]}"; do

        for BATCH in "${BATCHES[@]}"; do

            configure_service \
                "asr" \
                "$ASR_CONTAINER" \
                "ASR_MODEL_VARIANT" \
                "$VARIANT" \
                "$CORE" \
                "$BATCH"

            run_profiler \
                "asr" \
                "$VARIANT" \
                "$BATCH" \
                "$CORE" \
                "" \
                "localhost:50051"

        done
    done
done

echo ""
echo "ASR experiments completed."


echo "2. GENERATE CACHED TRANSCRIPTS"

prepare_cache

CACHE="$CACHE_DIR/asr_transcripts.json"
echo ""
echo "3. SENTIMENT"

for VARIANT in "${SENTIMENT_VARIANTS[@]}"; do
    for CORE in "${CORES[@]}"; do
        for BATCH in "${BATCHES[@]}"; do
            configure_service \
                "sentiment" \
                "$SENTIMENT_CONTAINER" \
                "SENTIMENT_MODEL_VARIANT" \
                "$VARIANT" \
                "$CORE" \
                "$BATCH"

            run_profiler \
                "sentiment" \
                "$VARIANT" \
                "$BATCH" \
                "$CORE" \
                "$CACHE" \
                "localhost:50052"

        done
    done
done


echo "ALL T6 EXPERIMENTS COMPLETED"
echo "Results: $RESULT_DIR"
