from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
PARENT_DIR = BASE_DIR.parent
PROFILE_DIR = BASE_DIR / "profiles"
RESULTS_DIR = PROFILE_DIR / "results"
T6_FILE = PARENT_DIR / "t6" / "t6_report.csv"
T7_FILE = PROFILE_DIR / "t7_report_end_to_end.csv"
OUTPUT_DIR = PARENT_DIR / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_RATE = 0.2

ASR_COLORS = {"whisper-tiny-onnx": "tab:blue", "avent-iq-whisper": "tab:orange",
              "whisper-tiny": "tab:green", "s2t-small-librispeech": "tab:red"}
SENT_COLORS = {"cardiffnlp": "tab:blue", "distilbert": "tab:orange",
               "tabularisai": "tab:green", "siebert": "tab:red"}
MARKERS = {1: "o", 2: "s", 4: "^", 8: "D"}


def to_bool(s):
    return (s.astype(str).str.strip().str.lower()
            .map({"true": True, "false": False}))


def load_t6():
    df = pd.read_csv(T6_FILE)
    df.columns = df.columns.str.strip()
    df = df.rename(columns={
        "Stage": "stage", "Variant": "variant", "Cores/replica": "cores",
        "p95 (ms)": "p95_ms", "Max throughput meeting SLO (RPS)": "max_tp",
        "Accuracy (%)": "accuracy"})
    for c in ["cores", "p95_ms", "max_tp", "accuracy"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def panel(ax, data, xcol, xlabel, ylabel, title, colors, by_cores=False):
    data = data.dropna(subset=[xcol, "accuracy"])   # ASR accuracy must be filled in t6_report.csv
    for variant, g in data.groupby("variant"):
        for cores, gg in (g.groupby("cores") if by_cores else [(None, g)]):
            ax.scatter(gg[xcol], gg["accuracy"], s=75, alpha=0.8,
                       marker=MARKERS.get(int(cores), "o") if by_cores else "o",
                       color=colors.get(variant, "gray"),
                       label=f"{variant}, {cores:g} cores" if by_cores else variant)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", alpha=0.5)
    if len(data):
        ax.legend(fontsize=7)


def plot_t6(t6):
    asr, sent = t6[t6.stage == "asr"].copy(), t6[t6.stage == "sentiment"]
    asr["p95_s"] = asr["p95_ms"] / 1000
    for fname, xa, xs, xl_a, xl_s in [
        ("plot1_accuracy_vs_p95_latency.png", "p95_s", "p95_ms",
         "p95 latency (s)", "p95 latency (ms)"),
        ("plot2_accuracy_vs_max_throughput.png", "max_tp", "max_tp",
         "Max throughput meeting SLO (RPS)", "Max throughput meeting SLO (RPS)")]:
        by_cores = xa == "max_tp"
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        panel(axes[0], asr, xa, xl_a, "Transcript accuracy (1 - WER, %)",
              "ASR: accuracy", ASR_COLORS, by_cores)
        panel(axes[1], sent, xs, xl_s, "Sentiment test accuracy (%)",
              "Sentiment: accuracy", SENT_COLORS, by_cores)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / fname, dpi=200, bbox_inches="tight")
        plt.close()


# ---------------- T7 ----------------
def raw_accuracy(path):
    """Accuracy (%) from a raw result CSV; failed/blank requests count as wrong."""
    if not path.exists():
        print(f"WARNING: missing {path}")
        return np.nan
    return to_bool(pd.read_csv(path)["correct"]).fillna(False).astype(float).mean() * 100


def e2e_accuracy(r):
    asr, sent, b = r["ASR Variant"], r["Sentiment Variant"], int(r["Batch"])
    ac, sc = float(r["ASR Cores"]), float(r["Sentiment Cores"])
    return raw_accuracy(
        RESULTS_DIR / "end_to_end" / asr / sent / f"b{b}" / f"a{ac:g}_s{sc:g}" /
        f"end-to-end_{asr}_{sent}_b{b}_r1_ac{ac:.1f}_sc{sc:.1f}_rate{TARGET_RATE}.csv")


def gold_accuracy(r):
    sent, b, sc = r["Sentiment Variant"], int(r["Batch"]), float(r["Sentiment Cores"])
    return raw_accuracy(
        RESULTS_DIR / "gold_ablation" / sent / f"b{b}" / f"c{sc:g}" /
        f"gold-ablation_whisper-large-v3_{sent}_b{b}_r1_ac1_sc{sc:.1f}_rate{TARGET_RATE}.csv")


def pareto_front(df):
    """Minimize Cost, maximize accuracy."""
    d = df.sort_values(["Cost", "accuracy"], ascending=[True, False])
    best, keep = -np.inf, []
    for idx, row in d.iterrows():
        if row["accuracy"] > best:
            keep.append(idx)
            best = row["accuracy"]
    return d.loc[keep]


def plot_t7():
    df = pd.read_csv(T7_FILE)
    df["slo_ok"] = to_bool(df["SLO @ 0.20 RPS"])
    df["accuracy"] = df.apply(e2e_accuracy, axis=1)
    df["gold_accuracy"] = df.apply(gold_accuracy, axis=1)
    df = df.dropna(subset=["Cost", "accuracy"])

    # Gold-input ablation: error left with perfect ASR vs. extra error caused by ASR
    df["error_with_perfect_asr"] = 100 - df["gold_accuracy"]
    df["asr_induced_loss"] = df["gold_accuracy"] - df["accuracy"]

    pareto = pareto_front(df[df["slo_ok"]])   # front over SLO-passing configs only

    fig, ax = plt.subplots(figsize=(10, 7), dpi=160)
    ax.scatter(df[~df.slo_ok]["Cost"], df[~df.slo_ok]["accuracy"], color="tab:red",
               marker="x", s=75, label="Fails SLO at 0.20 RPS")
    ax.scatter(df[df.slo_ok]["Cost"], df[df.slo_ok]["accuracy"], color="tab:green",
               marker="o", s=85, label="Meets SLO at 0.20 RPS")
    ax.plot(pareto["Cost"], pareto["accuracy"], color="black", linestyle="--",
            drawstyle="steps-post", marker="D", markersize=7, label="Pareto front")
    for _, r in pareto.iterrows():
        ax.annotate(f'{r["ASR Variant"]}\n{r["Sentiment Variant"]}\n'
                    f'B{int(r["Batch"])} ({r["ASR Cores"]:g}+{r["Sentiment Cores"]:g})',
                    (r["Cost"], r["accuracy"]), xytext=(6, 7),
                    textcoords="offset points", fontsize=7)
    ax.set_title("T7 End-to-End Cost vs. Accuracy")
    ax.set_xlabel("Cost (ASR cores + sentiment cores)")
    ax.set_ylabel("End-to-end test accuracy (%)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "plot3_t7_cost_accuracy_pareto.png", dpi=200, bbox_inches="tight")
    plt.close()

    df.to_csv(OUTPUT_DIR / "t7_results_with_accuracy.csv", index=False)
    pareto.to_csv(OUTPUT_DIR / "t7_pareto_configurations.csv", index=False)
    print(pareto[["ASR Variant", "Sentiment Variant", "Batch", "Cost", "accuracy"]].to_string(index=False))
    print(df.groupby("ASR Variant")[["accuracy", "gold_accuracy", "asr_induced_loss"]].mean().round(2))
    print(df.groupby("Sentiment Variant")[["accuracy", "gold_accuracy", "asr_induced_loss"]].mean().round(2))


if __name__ == "__main__":
    plot_t6(load_t6())
    plot_t7()
    print(f"Saved to {OUTPUT_DIR}")