#!/usr/bin/env bash
set -Eeuo pipefail

# Single entry point to regenerate all Milestone 2 profiling tables and plots.
#
# Usage:
#   ./run_profile.sh                # Default: regenerate tables & plots from existing T1/T6/T7 outputs
#   ./run_profile.sh --report-only  # Same as default (fast, non-destructive)
#   ./run_profile.sh --full         # Re-run full T6 per-stage and T7 end-to-end sweeps, then regenerate deliverables
#   ./run_profile.sh --scale        # Optional K3s scaling check via t4/scale.sh (e.g. ASR_REPLICAS=1 SENT_REPLICAS=1)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MODE="report-only"
RUN_SCALE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --report-only)
      MODE="report-only"
      shift
      ;;
    --full)
      MODE="full"
      shift
      ;;
    --scale)
      RUN_SCALE=1
      shift
      ;;
    -h|--help)
      sed -n '4,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$RUN_SCALE" -eq 1 ]]; then
  ASR_REPLICAS="${ASR_REPLICAS:-1}"
  SENT_REPLICAS="${SENT_REPLICAS:-1}"
  echo "[scale] Scaling K3s deployments via t4/scale.sh (asr=$ASR_REPLICAS, sentiment=$SENT_REPLICAS)..."
  bash "$ROOT/t4/scale.sh" asr "$ASR_REPLICAS"
  bash "$ROOT/t4/scale.sh" sentiment "$SENT_REPLICAS"
fi

if [[ "$MODE" == "full" ]]; then
  echo "[t6] Running per-stage profiling sweep..."
  bash "$ROOT/t6/profile_all.sh"

  echo "[t7] Running end-to-end profiling & gold-ablation sweep..."
  bash "$ROOT/t7/profile_all.sh"
fi

# Recompute T6 summary table if raw JSON outputs exist
if compgen -G "$ROOT/t6/profiles/results/*/*/*/*/*.json" > /dev/null 2>&1; then
  echo "[t6] Aggregating T6 results into t6/t6_report.csv..."
  (cd "$ROOT/t6" && python profile_report.py)
else
  echo "[t6] Using existing t6/t6_report.csv (raw JSON directory not populated)."
fi

echo "[deliverables] Generating tables and plots into $ROOT/reports/..."
python "$ROOT/generate_deliverables.py" --root "$ROOT" --out-dir "$ROOT/reports"

echo "Done. Outputs written to:"
echo "  - $ROOT/t6/t6_report.csv"
echo "  - $ROOT/reports/t6_summary.csv"
echo "  - $ROOT/reports/t7_summary.csv"
echo "  - $ROOT/reports/plot1_accuracy_vs_p95_latency.png"
echo "  - $ROOT/reports/plot2_accuracy_vs_max_throughput.png"
echo "  - $ROOT/reports/plot3_t7_cost_accuracy_pareto.png"
