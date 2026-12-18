#!/usr/bin/env python3
"""
Regenerate Milestone 2 Deliverable tables and plots from T1, T6, and T7 outputs.

Reads:
  - t1/t1_outputs/asr_test_wer.csv
  - t1/t1_outputs/offline_accuracy_and_ablation.csv
  - t6/t6_report.csv
  - t7/profiles/results/end_to_end/**/*.json

Writes:
  - reports/t6_summary.csv
  - reports/t7_summary.csv
  - reports/plot1_accuracy_vs_p95_latency.png
  - reports/plot2_accuracy_vs_max_throughput.png
  - reports/plot3_t7_cost_accuracy_pareto.png
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


SLO_MS = 55111.72
TARGET_RPS = 0.20

# T1 uses underscore names in offline_accuracy_and_ablation.csv whereas T6/T7 use hyphenated registry IDs.
ASR_ALIAS_TO_REGISTRY = {
    "whisper_tiny": "whisper-tiny",
    "libris_small": "s2t-small-librispeech",
    "avent_iq": "avent-iq-whisper",
    "whisper-tiny-onnx": "whisper-tiny-onnx",
    "pseudo_gold": "pseudo_gold",
}


def parse_float(val: str | float | int | None) -> float | None:
    if val is None or val == "" or val == "N/A":
        return None
    return float(val)


def load_t1_metrics(root: Path) -> tuple[dict[str, float], dict[str, float], dict[tuple[str, str], tuple[float, float]]]:
    wer_path = root / "t1" / "t1_outputs" / "asr_test_wer.csv"
    e2e_path = root / "t1" / "t1_outputs" / "offline_accuracy_and_ablation.csv"

    asr_wer: dict[str, float] = {}
    with wer_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            asr_wer[row["ASR model"].strip()] = float(row["Test Corpus WER"])

    sent_gold_f1: dict[str, float] = {}
    e2e_metrics: dict[tuple[str, str], tuple[float, float]] = {}
    with e2e_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sent = row["Sentiment model"].strip()
            asr_raw = row["ASR variant"].strip()
            if sent.startswith("BASELINE"):
                continue
            asr = ASR_ALIAS_TO_REGISTRY.get(asr_raw, asr_raw)
            macro_f1 = float(row["Macro-F1"])
            acc = float(row["Accuracy"])
            if asr == "pseudo_gold":
                sent_gold_f1[sent] = macro_f1
            else:
                e2e_metrics[(asr, sent)] = (macro_f1, acc)

    return asr_wer, sent_gold_f1, e2e_metrics


def load_t6_rows(root: Path) -> list[dict]:
    t6_path = root / "t6" / "t6_report.csv"
    rows = []
    with t6_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "stage": row["Stage"].strip(),
                    "variant": row["Variant"].strip(),
                    "batch": int(row["Batch"]),
                    "replicas": int(row["Replicas"]),
                    "cores": float(row["Cores/replica"]),
                    "cost": float(row["Cost"]),
                    "p50_ms": parse_float(row["p50 (ms)"]),
                    "p95_ms": parse_float(row["p95 (ms)"]),
                    "p99_ms": parse_float(row["p99 (ms)"]),
                    "max_tp": float(row["Max throughput meeting SLO (RPS)"]),
                    "acc_pct": parse_float(row["Accuracy (%)"]),
                }
            )
    return rows


def load_t7_summary(root: Path, e2e_metrics: dict[tuple[str, str], tuple[float, float]]) -> list[dict]:
    results_dir = root / "t7" / "profiles" / "results" / "end_to_end"
    groups: dict[tuple, list[dict]] = defaultdict(list)

    for path in sorted(results_dir.rglob("*.json")):
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("mode") != "end-to-end":
            continue
        key = (
            data["asr_variant"],
            data["sentiment_variant"],
            int(data["batch_size"]),
            int(data["asr_cores"]),
            int(data["sentiment_cores"]),
            int(data["replicas"]),
        )
        groups[key].append(data)

    summary_rows = []
    for (asr, sent, batch, ac, sc, replicas), runs in sorted(groups.items()):
        cost = replicas * (ac + sc)
        passing = [
            r
            for r in runs
            if r.get("meets_slo") is True
            and r.get("p95_ms") is not None
            and float(r["p95_ms"]) <= SLO_MS
        ]
        best = max(passing, key=lambda r: float(r["target_rps"]), default=None)
        run_02 = next((r for r in runs if abs(float(r["target_rps"]) - TARGET_RPS) < 1e-6), None)

        macro_f1, acc = e2e_metrics.get((asr, sent), (0.0, 0.0))
        summary_rows.append(
            {
                "asr": asr,
                "sent": sent,
                "batch": batch,
                "ac": ac,
                "sc": sc,
                "cost": cost,
                "max_tp": float(best["target_rps"]) if best else 0.0,
                "p50": round(float(best["p50_ms"]), 2) if best and best.get("p50_ms") is not None else None,
                "p95": round(float(best["p95_ms"]), 2) if best and best.get("p95_ms") is not None else None,
                "p99": round(float(best["p99_ms"]), 2) if best and best.get("p99_ms") is not None else None,
                "p95_02": round(float(run_02["p95_ms"]), 2) if run_02 and run_02.get("p95_ms") is not None else None,
                "slo_02": bool(run_02["meets_slo"]) if run_02 is not None else None,
                "macro_f1": macro_f1,
                "acc_pct": round(acc * 100.0, 2),
            }
        )
    return summary_rows


def write_t7_csv(out_path: Path, t7_rows: list[dict]) -> None:
    cols = [
        "ASR Variant",
        "Sentiment Variant",
        "Batch",
        "ASR Cores",
        "Sentiment Cores",
        "Cost (Cores)",
        "Max Throughput Meeting SLO (RPS)",
        "p50 at Max SLO (ms)",
        "p95 at Max SLO (ms)",
        "p99 at Max SLO (ms)",
        "p95 at 0.20 RPS (ms)",
        "Meets SLO at 0.20 RPS",
        "Offline Test Macro-F1",
        "Offline Test Accuracy (%)",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in t7_rows:
            writer.writerow(
                {
                    "ASR Variant": r["asr"],
                    "Sentiment Variant": r["sent"],
                    "Batch": r["batch"],
                    "ASR Cores": r["ac"],
                    "Sentiment Cores": r["sc"],
                    "Cost (Cores)": r["cost"],
                    "Max Throughput Meeting SLO (RPS)": r["max_tp"],
                    "p50 at Max SLO (ms)": r["p50"] if r["p50"] is not None else "N/A",
                    "p95 at Max SLO (ms)": r["p95"] if r["p95"] is not None else "N/A",
                    "p99 at Max SLO (ms)": r["p99"] if r["p99"] is not None else "N/A",
                    "p95 at 0.20 RPS (ms)": r["p95_02"] if r["p95_02"] is not None else "Incomplete",
                    "Meets SLO at 0.20 RPS": r["slo_02"] if r["slo_02"] is not None else "Incomplete",
                    "Offline Test Macro-F1": round(r["macro_f1"], 4),
                    "Offline Test Accuracy (%)": r["acc_pct"],
                }
            )


def generate_plots(
    out_dir: Path,
    asr_wer: dict[str, float],
    sent_gold_f1: dict[str, float],
    t6_rows: list[dict],
    t7_rows: list[dict],
) -> None:
    asr_colors = {
        "whisper-tiny-onnx": "#1f77b4",
        "avent-iq-whisper": "#ff7f0e",
        "whisper-tiny": "#2ca02c",
        "s2t-small-librispeech": "#d62728",
    }
    sent_colors = {
        "cardiffnlp": "#1f77b4",
        "distilbert": "#ff7f0e",
        "tabularisai": "#2ca02c",
        "siebert": "#d62728",
    }

    # Plot 1: Accuracy vs. p95 latency per variant
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    for variant, col in asr_colors.items():
        pts = [r for r in t6_rows if r["stage"] == "asr" and r["variant"] == variant and r["p95_ms"] is not None]
        xs = [r["p95_ms"] / 1000.0 for r in pts]
        ys = [(1.0 - asr_wer[variant]) * 100.0 for _ in pts]
        ax1.scatter(xs, ys, color=col, alpha=0.8, s=55, label=f"{variant} (WER={asr_wer[variant]:.3f})")
    ax1.axvline(SLO_MS / 1000.0, color="black", linestyle="--", linewidth=1.2, label="SLO (55.11s)")
    ax1.set_title("ASR Stage: Transcript Quality (1 - WER) vs. p95 Latency")
    ax1.set_xlabel("p95 Latency at Max Passing Rate (seconds)")
    ax1.set_ylabel("1 - Corpus WER (%) on Test Slice")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8, loc="lower right")

    for variant, col in sent_colors.items():
        pts = [r for r in t6_rows if r["stage"] == "sentiment" and r["variant"] == variant and r["p95_ms"] is not None]
        xs = [r["p95_ms"] for r in pts]
        ys = [sent_gold_f1[variant] for _ in pts]
        ax2.scatter(xs, ys, color=col, alpha=0.8, s=55, label=f"{variant} (F1={sent_gold_f1[variant]:.3f})")
    ax2.set_xscale("log")
    ax2.set_title("Sentiment Stage: Offline Macro-F1 (Pseudo-Gold) vs. p95 Latency")
    ax2.set_xlabel("p95 Latency at 0.20 RPS (ms, log scale)")
    ax2.set_ylabel("Test Slice Macro-F1 (Pseudo-Gold)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8, loc="center right")

    plt.tight_layout()
    plt.savefig(out_dir / "plot1_accuracy_vs_p95_latency.png")
    plt.close()

    # Plot 2: Accuracy vs. max throughput per variant
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    markers = {1.0: "o", 2.0: "s", 4.0: "^", 8.0: "D"}
    for variant, col in asr_colors.items():
        pts = [r for r in t6_rows if r["stage"] == "asr" and r["variant"] == variant]
        for c in (1.0, 2.0, 4.0, 8.0):
            sub = [r for r in pts if r["cores"] == c]
            if not sub:
                continue
            max_tp = max(r["max_tp"] for r in sub)
            y = (1.0 - asr_wer[variant]) * 100.0
            lbl = variant if c == 8.0 else None
            ax1.scatter(max_tp, y, color=col, marker=markers[c], s=70, alpha=0.85, edgecolors="black", linewidths=0.5, label=lbl)
    for c, m in markers.items():
        ax1.scatter([], [], color="gray", marker=m, s=60, label=f"{int(c)} core(s)")
    ax1.set_title("ASR Stage: Transcript Quality vs. Max Throughput Meeting SLO")
    ax1.set_xlabel("Max Tested Throughput Meeting SLO (RPS)")
    ax1.set_ylabel("1 - Corpus WER (%) on Test Slice")
    ax1.set_xlim(-0.02, 0.23)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8, loc="lower left", ncol=2)

    for variant, col in sent_colors.items():
        sub = [r for r in t6_rows if r["stage"] == "sentiment" and r["variant"] == variant]
        max_tp = max((r["max_tp"] for r in sub), default=0.20)
        ax2.scatter(max_tp, sent_gold_f1[variant], color=col, s=110, label=f"{variant} ({max_tp:.2f} RPS @ 1-8 cores)")
    ax2.set_title("Sentiment Stage: Offline Macro-F1 vs. Max Throughput Meeting SLO")
    ax2.set_xlabel("Max Tested Throughput Meeting SLO (RPS)")
    ax2.set_ylabel("Test Slice Macro-F1 (Pseudo-Gold)")
    ax2.set_xlim(0.0, 0.25)
    ax2.set_ylim(0.25, 0.65)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8, loc="lower left")

    plt.tight_layout()
    plt.savefig(out_dir / "plot2_accuracy_vs_max_throughput.png")
    plt.close()

    # Plot 3: T7 End-to-End Cost-Accuracy Pareto plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)
    meet_02 = [r for r in t7_rows if r["slo_02"] is True]
    meet_015 = [r for r in t7_rows if r["slo_02"] is not True and r["max_tp"] >= 0.15]
    fail_all = [r for r in t7_rows if r["slo_02"] is not True and r["max_tp"] < 0.15]

    ax1.scatter([r["cost"] for r in fail_all], [r["macro_f1"] for r in fail_all], color="#d62728", marker="x", s=70, label="Fails 0.05-0.20 RPS SLO")
    ax1.scatter([r["cost"] for r in meet_015], [r["macro_f1"] for r in meet_015], color="#ff7f0e", marker="^", s=75, label="Meets SLO up to 0.15 RPS only")
    ax1.scatter([r["cost"] for r in meet_02], [r["macro_f1"] for r in meet_02], color="#2ca02c", marker="o", s=80, label="Meets SLA at 0.20 RPS")

    if meet_02:
        pareto_pts = sorted(meet_02, key=lambda r: (r["cost"], -r["macro_f1"]))
        best = pareto_pts[0]
        ax1.scatter([best["cost"]], [best["macro_f1"]], s=180, facecolors="none", edgecolors="blue", linewidths=2.0, label="Pareto-optimal @ 0.20 RPS")
        ax1.annotate(
            f"Pareto Optimal (0.20 RPS)\n{best['asr']} + {best['sent']}\n({best['ac']}c ASR, {best['sc']}c Sent, Cost={best['cost']}, F1={best['macro_f1']:.4f})",
            xy=(best["cost"], best["macro_f1"]),
            xytext=(best["cost"] + 0.35, best["macro_f1"] - 0.03),
            arrowprops={"arrowstyle": "->", "color": "blue"},
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.3", "fc": "lightyellow", "ec": "blue", "alpha": 0.9},
        )

    ax1.set_title(f"T7 End-to-End Cost vs. Offline Macro-F1 ({len(t7_rows)} Configs)")
    ax1.set_xlabel("Total Cost (CPU Cores = ASR Cores + Sentiment Cores)")
    ax1.set_ylabel("Offline Test Slice Macro-F1 (n=1500)")
    ax1.set_xlim(3.0, 9.0)
    ax1.set_ylim(0.27, 0.65)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8, loc="lower left")

    pts_02 = [r for r in t7_rows if r["p95_02"] is not None]
    for r in pts_02:
        c = "#2ca02c" if r["slo_02"] else "#d62728"
        m = "o" if r["ac"] == 4 else "s"
        ax2.scatter(r["p95_02"] / 1000.0, r["macro_f1"], color=c, marker=m, s=75, alpha=0.85)

    passing_02 = sorted([r for r in pts_02 if r["slo_02"]], key=lambda r: r["p95_02"])
    pareto_lat = []
    max_f1 = -1.0
    for r in passing_02:
        if r["macro_f1"] > max_f1:
            pareto_lat.append(r)
            max_f1 = r["macro_f1"]
    if pareto_lat:
        ax2.plot([r["p95_02"] / 1000.0 for r in pareto_lat], [r["macro_f1"] for r in pareto_lat], "b--", linewidth=1.6, label="Latency-Accuracy Pareto Front")

    ax2.axvline(SLO_MS / 1000.0, color="black", linestyle="--", linewidth=1.2, label="SLO (55.11s)")
    ax2.scatter([], [], color="#2ca02c", marker="o", label="Meets 0.20 RPS SLO (ac=4, sc=2)")
    ax2.scatter([], [], color="#2ca02c", marker="s", label="Meets 0.20 RPS SLO (ac=2, sc=4)")
    ax2.scatter([], [], color="#d62728", marker="s", label="Fails 0.20 RPS SLO (ac=2, sc=4)")
    ax2.set_title("T7 Latency vs. Macro-F1 at 0.20 RPS")
    ax2.set_xlabel("End-to-End p95 Latency at 0.20 RPS (seconds)")
    ax2.set_ylabel("Offline Test Slice Macro-F1 (n=1500)")
    ax2.set_xlim(0, 230)
    ax2.set_ylim(0.27, 0.65)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=7.5, loc="lower right")

    plt.tight_layout()
    plt.savefig(out_dir / "plot3_t7_cost_accuracy_pareto.png")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Milestone 2 deliverable tables and plots.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent, help="Milestone2 repo root")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to <root>/reports)")
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = (args.out_dir or (root / "reports")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    asr_wer, sent_gold_f1, e2e_metrics = load_t1_metrics(root)
    t6_rows = load_t6_rows(root)
    t7_rows = load_t7_summary(root, e2e_metrics)

    shutil.copyfile(root / "t6" / "t6_report.csv", out_dir / "t6_summary.csv")
    write_t7_csv(out_dir / "t7_summary.csv", t7_rows)
    generate_plots(out_dir, asr_wer, sent_gold_f1, t6_rows, t7_rows)

    print(f"Generated tables and plots in {out_dir} ({len(t6_rows)} T6 rows, {len(t7_rows)} T7 configs).")


if __name__ == "__main__":
    main()
