import csv
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path("profiles/results")
OUTPUT = Path("t6_report.csv")
SLO_MS = 55111.72

records = []
for path in sorted(ROOT.rglob("*.json")):
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            records.append(data)

    except (OSError, json.JSONDecodeError) as error:
        print(f"Skipping {path}: {error}")

if not records:
    raise SystemExit("No experiment results found.")
print(f"Loaded {len(records)} experiment results.")



groups = defaultdict(list)
for record in records:
    key = (
        record.get("stage"),
        record.get("variant"),
        record.get("batch_size"),
        record.get("replicas"),
        record.get("cores_per_replica"),
    )

    groups[key].append(record)


# GENERATE T6 REPORT
report = []
for key, runs in sorted(groups.items()):
    stage, variant, batch, replicas, cores = key
    cost = replicas * cores

    # Select the highest tested throughput
    # whose p95 latency meets the SLO.
    passing = [
        r for r in runs
        if r.get("meets_slo") is True
        and r.get("successful_throughput_rps") is not None
        and r.get("p95_ms") is not None
        and r["p95_ms"] <= SLO_MS
    ]

    best = max(passing, key=lambda r: r["successful_throughput_rps"], default=None)

    # Accuracy is independent of CPU allocation.
    # Calculate it from successful measurements.
    accuracy_values = [ r["accuracy_percent"] for r in runs if r.get("accuracy_percent") is not None ]

    accuracy = round(sum(accuracy_values) / len(accuracy_values), 2) if accuracy_values else "N/A"

    # Calculate latency breakdown using the
    # measurements at the maximum passing rate.
    if best:
        queue = best.get("queue_p95_ms")
        inference = best.get("inference_p95_ms")
        network = best.get("network_serialization_p95_ms")
        components = {
            "Queueing": queue,
            "Inference": inference,
            "Network/serialization": network
        }
        available = { name: value for name, value in components.items() if value is not None }

        p50 = best.get("p50_ms")
        p95 = best.get("p95_ms")
        p99 = best.get("p99_ms")
        throughput = best.get("successful_throughput_rps")
        bottleneck = max(available, key=available.get) if available else "Unavailable"
        notes = (
            f"Queueing p95: {queue} ms; "
            f"Inference p95: {inference} ms; "
            f"Network/serialization p95: {network} ms; "
            f"Dominant component: {bottleneck}"
        )
        

    else:
        p50 = None
        p95 = None
        p99 = None
        throughput = None
        notes = "No tested rate met the SLO."

    report.append({
        "Stage": stage,
        "Variant": variant,
        "Batch": batch,
        "Replicas": replicas,
        "Cores/replica": cores,
        "Cost": cost,
        "p50 (ms)": p50,
        "p95 (ms)": p95,
        "p99 (ms)": p99,
        "Max throughput meeting SLO (RPS)": throughput,
        "Accuracy (%)": accuracy,
        "Notes": notes
    })

# SAVE ONLY REQUIRED REPORT
columns = [ "Stage", "Variant", "Batch", "Replicas", "Cores/replica", "Cost", "p50 (ms)", "p95 (ms)", "p99 (ms)", "Max throughput meeting SLO (RPS)", "Accuracy (%)", "Notes" ]
with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(report)

print(f"\nT6 report saved: {OUTPUT}")
print(f"Total configurations: {len(report)}")
