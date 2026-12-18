
#!/bin/bash

set -e

mkdir -p t5/results/t0

for RATE in 0.01 0.02 0.03 0.04 0.05 0.08 0.1 0.12 0.16; do
    NAME=$(echo "$RATE" | tr '.' '_')

    python t5/load_generator.py \
        --rate "$RATE" \
        --duration 1800 \
        --workers 4 \
        --output-dir "t5/results/t0/${NAME}rps"
done
