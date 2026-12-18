
import json
import csv
from pathlib import Path
from collections import defaultdict


BASE = Path("t7/profiles/results")
OUTPUT_DIR = Path("t7/profiles")


def generate_report(mode):
    ROOT = BASE / mode
    OUTPUT = OUTPUT_DIR / f"t7_report_{mode}.csv"

    results = defaultdict(dict)

    # Read all experiment JSON files
    for path in ROOT.rglob("*.json"):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)

            if data.get("mode") != (
                "end-to-end" if mode == "end_to_end"
                else "gold-ablation"
            ):
                continue

            if mode == "end_to_end":
                key = (
                    data["asr_variant"],
                    data["sentiment_variant"],
                    data["batch_size"],
                    data["asr_cores"],
                    data["sentiment_cores"],
                )
            else:
                key = (
                    data["sentiment_variant"],
                    data["batch_size"],
                    data["sentiment_cores"],
                )

            rate = float(data["target_rps"])
            results[key][rate] = data

        except (KeyError, ValueError, json.JSONDecodeError) as e:
            print(f"Skipping {path}: {e}")

    rows = []

    for key, rates in sorted(results.items()):

        # Find highest target rate meeting SLO
        passing = [
            (rate, data)
            for rate, data in rates.items()
            if data.get("meets_slo") is True
        ]

        if passing:
            max_rate, max_data = max(
                passing, key=lambda x: x[0]
            )
            max_p50 = max_data.get("p50_ms")
            max_p95 = max_data.get("p95_ms")
            max_p99 = max_data.get("p99_ms")
        else:
            max_rate = 0.0
            max_p50 = None
            max_p95 = None
            max_p99 = None

        # Results at 0.20 RPS
        rate_020 = rates.get(0.20)

        if rate_020:
            p50_020 = rate_020.get("p50_ms")
            p95_020 = rate_020.get("p95_ms")
            p99_020 = rate_020.get("p99_ms")
            throughput_020 = rate_020.get(
                "successful_throughput_rps"
            )
            slo_020 = rate_020.get("meets_slo")
        else:
            p50_020 = None
            p95_020 = None
            p99_020 = None
            throughput_020 = None
            slo_020 = "Incomplete"

        if mode == "end_to_end":
            asr, sentiment, batch, asr_cores, sentiment_cores = key

            row = {
                "ASR Variant": asr,
                "Sentiment Variant": sentiment,
                "Batch": batch,
                "ASR Cores": asr_cores,
                "Sentiment Cores": sentiment_cores,
                "Cost": asr_cores + sentiment_cores,
            }

        else:
            sentiment, batch, sentiment_cores = key

            row = {
                "ASR Variant": "whisper-large-v3 (pseudo-gold)",
                "Sentiment Variant": sentiment,
                "Batch": batch,
                "ASR Cores": 0,
                "Sentiment Cores": sentiment_cores,
                "Cost": sentiment_cores,
            }

        row.update({
            "Max TP Meeting SLO": max_rate,
            "p50 @ Max SLO": max_p50,
            "p95 @ Max SLO": max_p95,
            "p99 @ Max SLO": max_p99,
            "p50 @ 0.20 RPS": p50_020,
            "p95 @ 0.20 RPS": p95_020,
            "p99 @ 0.20 RPS": p99_020,
            "Throughput @ 0.20 RPS": throughput_020,
            "SLO @ 0.20 RPS": slo_020,
        })

        rows.append(row)

    fields = [
        "ASR Variant",
        "Sentiment Variant",
        "Batch",
        "ASR Cores",
        "Sentiment Cores",
        "Cost",
        "Max TP Meeting SLO",
        "p50 @ Max SLO",
        "p95 @ Max SLO",
        "p99 @ Max SLO",
        "p50 @ 0.20 RPS",
        "p95 @ 0.20 RPS",
        "p99 @ 0.20 RPS",
        "Throughput @ 0.20 RPS",
        "SLO @ 0.20 RPS",
    ]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n========================================")
    print(f"REPORT: {mode.upper()}")
    print(f"========================================")
    print(f"Configurations found: {len(rows)}")
    print(f"Summary saved to: {OUTPUT}")

    for row in rows:
        print(
            f'{row["Sentiment Variant"]:15} '
            f'batch={row["Batch"]} '
            f'cores={row["Sentiment Cores"]} '
            f'max_SLO={row["Max TP Meeting SLO"]} '
            f'p95={row["p95 @ Max SLO"]} '
            f'p95_020={row["p95 @ 0.20 RPS"]} '
            f'SLO_020={row["SLO @ 0.20 RPS"]}'
        )


# Generate both master reports
generate_report("end_to_end")
generate_report("gold_ablation")

print("\nBoth master reports generated successfully.")