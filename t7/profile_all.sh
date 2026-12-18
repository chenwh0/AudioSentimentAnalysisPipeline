
#!/usr/bin/env bash

set -Eeuo pipefail

ROOT="$(pwd)"
ENV_FILE="$ROOT/.env"
PROFILER="$ROOT/t7/profile.py"
POOL="$ROOT/test_slice/test_slice.parquet"

OUT="$ROOT/t7/profiles"
LOG_DIR="$OUT/logs"
RESULT_DIR="$OUT/results"

mkdir -p "$LOG_DIR" "$RESULT_DIR"

# ASR variants
ASR_VARIANTS=(
    "s2t-small-librispeech"
    "avent-iq-whisper"
    "whisper-tiny"
    "whisper-tiny-onnx"
)

# Sentiment variants
SENTIMENT_VARIANTS=(
    "cardiffnlp"
    "tabularisai"
    "siebert"
    "distilbert"
)

# Resource configurations
ASR_CORES=(2 4 4)
SENTIMENT_CORES=(4 2 4)
BATCHES=(4 4 8)

# Request rates
RATES="0.05,0.1,0.15,0.2"

# Duration per rate
DURATION=120

# Concurrent workers
WORKERS=64

# RPC timeout
TIMEOUT=300

# Calibrated SLA
SLO_MS=55111.72

# Containers
ASR_CONTAINER="asr-server"
SENTIMENT_CONTAINER="sentiment-server"

# Services
ASR_SERVICE="asr"
SENTIMENT_SERVICE="sentiment"

# Validate environment
if [[ ! -f "$ENV_FILE" ]]; then
    echo "ERROR: .env not found"
    exit 1
fi

if [[ ! -f "$POOL" ]]; then
    echo "ERROR: Test slice not found: $POOL"
    exit 1
fi

if [[ ! -f "$PROFILER" ]]; then
    echo "ERROR: T7 profiler not found: $PROFILER"
    exit 1
fi

if [[ ${#ASR_CORES[@]} -ne ${#SENTIMENT_CORES[@]} ||
      ${#ASR_CORES[@]} -ne ${#BATCHES[@]} ]]; then
    echo "ERROR: Resource profile arrays must have equal lengths."
    exit 1
fi

# Verify containers exist
docker inspect "$ASR_CONTAINER" >/dev/null
docker inspect "$SENTIMENT_CONTAINER" >/dev/null

# BACKUP ORIGINAL ENVIRONMENT
ENV_BACKUP="$(mktemp)"
cp "$ENV_FILE" "$ENV_BACKUP"

# BACKUP ORIGINAL CPU ALLOCATIONS
ORIGINAL_ASR_NANO=$(docker inspect "$ASR_CONTAINER" \
    --format '{{.HostConfig.NanoCpus}}')

ORIGINAL_SENTIMENT_NANO=$(docker inspect "$SENTIMENT_CONTAINER" \
    --format '{{.HostConfig.NanoCpus}}')

echo "Original ASR NanoCPUs: $ORIGINAL_ASR_NANO"
echo "Original sentiment NanoCPUs: $ORIGINAL_SENTIMENT_NANO"

# CLEANUP AND RESTORE
cleanup() {
    echo ""
    echo "RESTORING ORIGINAL ENVIRONMENT"
    echo "======================================="

    set +e

    # Restore original .env
    cp "$ENV_BACKUP" "$ENV_FILE"

    # Recreate original services
    docker compose up -d --force-recreate \
        "$ASR_SERVICE" "$SENTIMENT_SERVICE"

    # Restore original ASR CPU allocation
    if [[ "$ORIGINAL_ASR_NANO" -gt 0 ]]; then
        ORIGINAL_ASR_CORES=$(awk \
            -v n="$ORIGINAL_ASR_NANO" \
            'BEGIN {printf "%.9f", n/1000000000}')

        docker update --cpus "$ORIGINAL_ASR_CORES" "$ASR_CONTAINER"
    fi

    # Restore original sentiment CPU allocation
    if [[ "$ORIGINAL_SENTIMENT_NANO" -gt 0 ]]; then
        ORIGINAL_SENTIMENT_CORES=$(awk \
            -v n="$ORIGINAL_SENTIMENT_NANO" \
            'BEGIN {printf "%.9f", n/1000000000}')

        docker update --cpus "$ORIGINAL_SENTIMENT_CORES" "$SENTIMENT_CONTAINER"
    fi

    echo ""
    echo "Restored CPU allocations:"

    docker inspect "$ASR_CONTAINER" \
        --format 'ASR NanoCPUs={{.HostConfig.NanoCpus}}'

    docker inspect "$SENTIMENT_CONTAINER" \
        --format 'Sentiment NanoCPUs={{.HostConfig.NanoCpus}}'

    rm -f "$ENV_BACKUP"

    echo "Environment restoration completed."
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM


# UPDATE ENVIRONMENT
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


# APPLY AND VERIFY CPU LIMIT
set_cpu_limit() {
    local CONTAINER="$1"
    local CORES_VALUE="$2"
    local EXPECTED

    EXPECTED=$((CORES_VALUE * 1000000000))

    echo "Applying $CORES_VALUE CPU cores to $CONTAINER"

    docker update --cpus "$CORES_VALUE" "$CONTAINER"

    local ACTUAL
    ACTUAL=$(docker inspect "$CONTAINER" \
        --format '{{.HostConfig.NanoCpus}}')

    echo "Expected NanoCPUs: $EXPECTED"
    echo "Actual NanoCPUs:   $ACTUAL"

    if [[ "$ACTUAL" -ne "$EXPECTED" ]]; then
        echo "ERROR: CPU allocation mismatch for $CONTAINER"
        exit 1
    fi

    echo "CPU allocation verified."
}


# CONFIGURE ASR
configure_asr() {

    local VARIANT="$1"
    local CORES_VALUE="$2"
    local BATCH="$3"

    echo ""
    echo "Configuring ASR"
    echo "Variant: $VARIANT"
    echo "CPU cores: $CORES_VALUE"
    echo "Batch size: $BATCH"

    set_env "ASR_MODEL_VARIANT" "$VARIANT"
    set_env "BATCH_SIZE" "$BATCH"

    docker compose up -d --force-recreate "$ASR_SERVICE"

    wait_ready "$ASR_CONTAINER"

    set_cpu_limit "$ASR_CONTAINER" "$CORES_VALUE"
}


# CONFIGURE SENTIMENT
configure_sentiment() {

    local VARIANT="$1"
    local CORES_VALUE="$2"
    local BATCH="$3"

    echo ""
    echo "Configuring sentiment"
    echo "Variant: $VARIANT"
    echo "CPU cores: $CORES_VALUE"
    echo "Batch size: $BATCH"

    set_env "SENTIMENT_MODEL_VARIANT" "$VARIANT"
    set_env "BATCH_SIZE" "$BATCH"

    docker compose up -d --force-recreate "$SENTIMENT_SERVICE"

    wait_ready "$SENTIMENT_CONTAINER"

    set_cpu_limit "$SENTIMENT_CONTAINER" "$CORES_VALUE"
}


# VERIFY BOTH END-TO-END CONTAINERS
verify_end_to_end_resources() {

    local ASR_CORE="$1"
    local SENTIMENT_CORE="$2"

    echo ""
    echo "Verifying end-to-end CPU allocations..."

    # Reapply both limits in case Compose recreated a dependency.
    set_cpu_limit "$ASR_CONTAINER" "$ASR_CORE"
    set_cpu_limit "$SENTIMENT_CONTAINER" "$SENTIMENT_CORE"
}


# RUN END-TO-END EXPERIMENT
run_end_to_end() {

    local ASR_VARIANT="$1"
    local SENTIMENT_VARIANT="$2"
    local ASR_CORE="$3"
    local SENTIMENT_CORE="$4"
    local BATCH="$5"

    local PROFILE_DIR="$RESULT_DIR/end_to_end/$ASR_VARIANT/$SENTIMENT_VARIANT/b${BATCH}/a${ASR_CORE}_s${SENTIMENT_CORE}"

    mkdir -p "$PROFILE_DIR"

    local LOG_FILE="$LOG_DIR/e2e_${ASR_VARIANT}_${SENTIMENT_VARIANT}_b${BATCH}_a${ASR_CORE}_s${SENTIMENT_CORE}.log"

    echo ""
    echo "RUNNING T7 END-TO-END EXPERIMENT"
    echo "ASR: $ASR_VARIANT"
    echo "Sentiment: $SENTIMENT_VARIANT"
    echo "ASR cores: $ASR_CORE"
    echo "Sentiment cores: $SENTIMENT_CORE"
    echo "Batch size: $BATCH"
    echo "Total cost: $((ASR_CORE + SENTIMENT_CORE))"
    echo "Rates: $RATES"
    echo "Duration: $DURATION"

    verify_end_to_end_resources "$ASR_CORE" "$SENTIMENT_CORE"

    python "$PROFILER" \
        --mode end-to-end \
        --pool "$POOL" \
        --asr-variant "$ASR_VARIANT" \
        --sentiment-variant "$SENTIMENT_VARIANT" \
        --asr-address localhost:50051 \
        --sentiment-address localhost:50052 \
        --asr-cores "$ASR_CORE" \
        --sentiment-cores "$SENTIMENT_CORE" \
        --batch-size "$BATCH" \
        --replicas 1 \
        --rates "$RATES" \
        --duration "$DURATION" \
        --workers "$WORKERS" \
        --timeout "$TIMEOUT" \
        --slo-ms "$SLO_MS" \
        --output-dir "$PROFILE_DIR" \
        2>&1 | tee "$LOG_FILE"

    echo "Completed: $ASR_VARIANT + $SENTIMENT_VARIANT"
}


# RUN GOLD-INPUT ABLATION
run_gold_ablation() {

    local SENTIMENT_VARIANT="$1"
    local SENTIMENT_CORE="$2"
    local BATCH="$3"

    local PROFILE_DIR="$RESULT_DIR/gold_ablation/$SENTIMENT_VARIANT/b${BATCH}/c${SENTIMENT_CORE}"

    mkdir -p "$PROFILE_DIR"

    local LOG_FILE="$LOG_DIR/gold_${SENTIMENT_VARIANT}_b${BATCH}_c${SENTIMENT_CORE}.log"

    echo ""
    echo "RUNNING T7 GOLD-INPUT ABLATION"
    echo "Sentiment: $SENTIMENT_VARIANT"
    echo "Sentiment cores: $SENTIMENT_CORE"
    echo "Batch size: $BATCH"
    echo "Input: pseudo_gold_transcript"

    # Verify sentiment allocation
    set_cpu_limit "$SENTIMENT_CONTAINER" "$SENTIMENT_CORE"

    python "$PROFILER" \
        --mode gold-ablation \
        --pool "$POOL" \
        --gold-column pseudo_gold_transcript \
        --sentiment-variant "$SENTIMENT_VARIANT" \
        --sentiment-address localhost:50052 \
        --sentiment-cores "$SENTIMENT_CORE" \
        --batch-size "$BATCH" \
        --replicas 1 \
        --rates "$RATES" \
        --duration "$DURATION" \
        --workers "$WORKERS" \
        --timeout "$TIMEOUT" \
        --slo-ms "$SLO_MS" \
        --output-dir "$PROFILE_DIR" \
        2>&1 | tee "$LOG_FILE"

    echo "Completed gold ablation: $SENTIMENT_VARIANT"
}


# START EXPERIMENTS
echo ""
echo "========================================"
echo "STARTING T7 EXPERIMENTS"
echo "========================================"

echo "Test slice: $POOL"
echo "ASR variants: ${#ASR_VARIANTS[@]}"
echo "Sentiment variants: ${#SENTIMENT_VARIANTS[@]}"
echo "Resource profiles: ${#ASR_CORES[@]}"
echo "Rates: $RATES"
echo "Duration per rate: $DURATION"

echo ""
echo "Estimated end-to-end configurations: $(( ${#ASR_VARIANTS[@]} * ${#SENTIMENT_VARIANTS[@]} * ${#ASR_CORES[@]} ))"

: <<'END_PHASE_1'
echo ""
echo "========================================"
echo "PHASE 1: END-TO-END EXPERIMENTS"
echo "========================================"

for i in "${!ASR_CORES[@]}"; do

    ASR_CORE="${ASR_CORES[$i]}"
    SENTIMENT_CORE="${SENTIMENT_CORES[$i]}"
    BATCH="${BATCHES[$i]}"

    for ASR_VARIANT in "${ASR_VARIANTS[@]}"; do

        for SENTIMENT_VARIANT in "${SENTIMENT_VARIANTS[@]}"; do

            configure_asr \
                "$ASR_VARIANT" \
                "$ASR_CORE" \
                "$BATCH"

            configure_sentiment \
                "$SENTIMENT_VARIANT" \
                "$SENTIMENT_CORE" \
                "$BATCH"

            run_end_to_end \
                "$ASR_VARIANT" \
                "$SENTIMENT_VARIANT" \
                "$ASR_CORE" \
                "$SENTIMENT_CORE" \
                "$BATCH"

        done
    done
done

echo ""
echo "END-TO-END EXPERIMENTS COMPLETED"
END_PHASE_1

# PHASE 2: GOLD-INPUT ABLATION
echo ""
echo "========================================"
echo "PHASE 2: GOLD-INPUT ABLATION"
echo "========================================"

for i in "${!SENTIMENT_CORES[@]}"; do

    SENTIMENT_CORE="${SENTIMENT_CORES[$i]}"
    BATCH="${BATCHES[$i]}"

    for SENTIMENT_VARIANT in "${SENTIMENT_VARIANTS[@]}"; do

        configure_sentiment \
            "$SENTIMENT_VARIANT" \
            "$SENTIMENT_CORE" \
            "$BATCH"

        run_gold_ablation \
            "$SENTIMENT_VARIANT" \
            "$SENTIMENT_CORE" \
            "$BATCH"

    done
done

echo ""
echo "========================================"
echo "ALL T7 EXPERIMENTS COMPLETED"
echo "========================================"

echo "Results: $RESULT_DIR"
echo "Logs: $LOG_DIR"
