from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# PATHS AND SETTINGS
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
PARENT_DIR = BASE_DIR.parent

PROFILE_DIR = BASE_DIR / "profiles"
RESULTS_DIR = PROFILE_DIR / "results"

T6_FILE = PARENT_DIR / "t6" / "t6_report.csv"
T7_FILE = PROFILE_DIR / "t7_report_end_to_end.csv"

OUTPUT_DIR = PROFILE_DIR / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_RATE = 0.20
SLO_MS = 55110  # Replace if your actual SLA threshold differs.

ASR_COLORS = {
    "whisper-tiny-onnx": "tab:blue",
    "avent-iq-whisper": "tab:orange",
    "whisper-tiny": "tab:green",
    "s2t-small-librispeech": "tab:red",
}

SENT_COLORS = {
    "cardiffnlp": "tab:blue",
    "distilbert": "tab:orange",
    "tabularisai": "tab:green",
    "siebert": "tab:red",
}


# ============================================================
# LOAD T6 STAGE-LEVEL RESULTS
# ============================================================
def load_t6():
    df = pd.read_csv(T6_FILE)

    # Remove accidental whitespace from CSV headers
    df.columns = df.columns.str.strip()

    df = df.rename(columns={
        "Stage": "stage",
        "Variant": "variant",
        "Cores/replica": "cores",
        "p95 (ms)": "p95_ms",
        "Max throughput meeting SLO (RPS)": "max_tp",
        "Accuracy (%)": "accuracy",
    })

    required = {"stage", "variant", "cores", "p95_ms", "max_tp", "accuracy"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"T6 CSV missing columns: {missing}\n"
            f"Actual columns: {df.columns.tolist()}"
        )

    for col in ["cores", "p95_ms", "max_tp", "accuracy"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# ============================================================
# LOAD T7 END-TO-END SUMMARY
# ============================================================

def load_t7():
    if not T7_FILE.exists():
        raise FileNotFoundError(f"Missing {T7_FILE}")

    df = pd.read_csv(T7_FILE)

    required = {
        "ASR Variant",
        "Sentiment Variant",
        "Batch",
        "ASR Cores",
        "Sentiment Cores",
        "Cost",
        "p95 @ 0.20 RPS",
        "SLO @ 0.20 RPS",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"T7 CSV missing columns: {missing}")

    return df


# ============================================================
# GET END-TO-END ACCURACY FROM RAW RESULT CSV
# ============================================================

def get_end_to_end_accuracy(row):
    asr = row["ASR Variant"]
    sent = row["Sentiment Variant"]

    batch = int(row["Batch"])
    ac = float(row["ASR Cores"])
    sc = float(row["Sentiment Cores"])

    # Folder structure:
    # end_to_end/ASR/SENTIMENT/b4/a4_s2/

    config_dir = f"a{ac:g}_s{sc:g}"

    result_dir = (
        RESULTS_DIR
        / "end_to_end"
        / asr
        / sent
        / f"b{batch}"
        / config_dir
    )

    filename = (
        f"end-to-end_{asr}_{sent}_b{batch}_r1_"
        f"ac{ac:.1f}_sc{sc:.1f}_rate{TARGET_RATE}.csv"
    )

    result_file = result_dir / filename

    if not result_file.exists():
        print(f"WARNING: Missing raw result: {result_file}")
        return np.nan

    raw = pd.read_csv(result_file)

    if "correct" not in raw.columns:
        print(f"WARNING: No 'correct' column in {result_file}")
        return np.nan

    correct = raw["correct"]

    # Handle either boolean or string values.
    if correct.dtype == object:
        correct = (
            correct.astype(str)
            .str.strip()
            .str.lower()
            .map({"true": True, "false": False})
        )

    correct = correct.dropna()

    if len(correct) == 0:
        return np.nan

    return correct.astype(float).mean()


# ============================================================
# PLOT 1: ACCURACY VS. P95 LATENCY
# ============================================================

def plot_accuracy_vs_p95(t6):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # ---------------- ASR ----------------

    ax = axes[0]
    asr_data = t6[t6["stage"] == "asr"]

    for variant, group in asr_data.groupby("variant"):
        ax.scatter(
            group["p95_ms"] / 1000,
            group["accuracy"] * 100,
            s=75,
            alpha=0.8,
            color=ASR_COLORS.get(variant, "gray"),
            label=variant,
        )

    ax.set_title("ASR: Accuracy vs. p95 Latency")
    ax.set_xlabel("p95 Latency (seconds)")
    ax.set_ylabel("Transcript Accuracy (1 - WER, %)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8)

    # ---------------- SENTIMENT ----------------

    ax = axes[1]
    sent_data = t6[t6["stage"] == "sentiment"]

    for variant, group in sent_data.groupby("variant"):
        ax.scatter(
            group["p95_ms"],
            group["accuracy"],
            s=75,
            alpha=0.8,
            color=SENT_COLORS.get(variant, "gray"),
            label=variant,
        )

    ax.set_title("Sentiment: Macro-F1 vs. p95 Latency")
    ax.set_xlabel("p95 Latency (ms)")
    ax.set_ylabel("Test Macro-F1")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "plot1_accuracy_vs_p95_latency.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    print("Created plot1_accuracy_vs_p95_latency.png")


# ============================================================
# PLOT 2: ACCURACY VS. MAXIMUM PASSING THROUGHPUT
# ============================================================

def plot_accuracy_vs_throughput(t6):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    markers = {
        1: "o",
        2: "s",
        4: "^",
        8: "D",
    }

    # ---------------- ASR ----------------

    ax = axes[0]
    asr_data = t6[t6["stage"] == "asr"]

    for variant, group in asr_data.groupby("variant"):
        for cores, core_group in group.groupby("cores"):
            ax.scatter(
                core_group["max_tp"],
                core_group["accuracy"] * 100,
                s=75,
                marker=markers.get(int(cores), "o"),
                alpha=0.8,
                color=ASR_COLORS.get(variant, "gray"),
                label=f"{variant}, {cores:g} cores",
            )

    ax.set_title("ASR: Accuracy vs. Maximum Passing Throughput")
    ax.set_xlabel("Maximum Throughput Meeting SLO (RPS)")
    ax.set_ylabel("Transcript Accuracy (1 - WER, %)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=7)

    # ---------------- SENTIMENT ----------------

    ax = axes[1]
    sent_data = t6[t6["stage"] == "sentiment"]

    for variant, group in sent_data.groupby("variant"):
        for cores, core_group in group.groupby("cores"):
            ax.scatter(
                core_group["max_tp"],
                core_group["accuracy"],
                s=75,
                marker=markers.get(int(cores), "o"),
                alpha=0.8,
                color=SENT_COLORS.get(variant, "gray"),
                label=f"{variant}, {cores:g} cores",
            )

    ax.set_title("Sentiment: Macro-F1 vs. Maximum Passing Throughput")
    ax.set_xlabel("Maximum Throughput Meeting SLO (RPS)")
    ax.set_ylabel("Test Macro-F1")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "plot2_accuracy_vs_max_throughput.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    print("Created plot2_accuracy_vs_max_throughput.png")


# ============================================================
# PARETO FRONT: MINIMIZE COST, MAXIMIZE ACCURACY
# ============================================================

def get_pareto_front(df):
    """
    A configuration is Pareto-optimal if no other configuration
    has both:
      - lower or equal cost
      - higher or equal accuracy

    with at least one strict improvement.
    """

    points = df[["Cost", "accuracy"]].to_numpy()

    pareto_indices = []

    for i, (cost_i, acc_i) in enumerate(points):
        dominated = False

        for j, (cost_j, acc_j) in enumerate(points):
            if i == j:
                continue

            if (
                cost_j <= cost_i
                and acc_j >= acc_i
                and (
                    cost_j < cost_i
                    or acc_j > acc_i
                )
            ):
                dominated = True
                break

        if not dominated:
            pareto_indices.append(i)

    front = df.iloc[pareto_indices].copy()
    return front.sort_values("Cost")


# ============================================================
# PLOT 3: T7 END-TO-END COST-ACCURACY PARETO
# ============================================================

def plot_t7_pareto(t7):
    df = t7.copy()

    # Calculate accuracy from each matching raw test-result CSV.
    df["accuracy"] = df.apply(
        get_end_to_end_accuracy,
        axis=1,
    )

    df["Cost"] = pd.to_numeric(df["Cost"], errors="coerce")
    df["p95 @ 0.20 RPS"] = pd.to_numeric(
        df["p95 @ 0.20 RPS"],
        errors="coerce",
    )

    # Normalize SLA values.
    df["SLO @ 0.20 RPS"] = (
        df["SLO @ 0.20 RPS"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False})
    )

    df = df.dropna(
        subset=["Cost", "accuracy", "SLO @ 0.20 RPS"]
    )

    if df.empty:
        raise ValueError(
            "No valid T7 configurations with accuracy were found. "
            "Check the raw result paths and filenames."
        )

    # Calculate Pareto front across all configurations.
    pareto = get_pareto_front(df)

    fig, ax = plt.subplots(figsize=(10, 7), dpi=160)

    # SLA pass/fail points.
    passing = df[df["SLO @ 0.20 RPS"] == True]
    failing = df[df["SLO @ 0.20 RPS"] == False]

    ax.scatter(
        failing["Cost"],
        failing["accuracy"],
        color="tab:red",
        marker="x",
        s=75,
        label="Fails SLA at 0.20 RPS",
    )

    ax.scatter(
        passing["Cost"],
        passing["accuracy"],
        color="tab:green",
        marker="o",
        s=85,
        label="Meets SLA at 0.20 RPS",
    )

    # Pareto front.
    ax.plot(
        pareto["Cost"],
        pareto["accuracy"],
        color="black",
        linestyle="--",
        linewidth=1.8,
        marker="D",
        markersize=7,
        label="Pareto Front",
    )

    # Annotate Pareto configurations.
    for _, row in pareto.iterrows():
        label = (
            f'{row["ASR Variant"]}\n'
            f'{row["Sentiment Variant"]}\n'
            f'B{int(row["Batch"])} '
            f'({row["ASR Cores"]:g}+{row["Sentiment Cores"]:g} cores)'
        )

        ax.annotate(
            label,
            (row["Cost"], row["accuracy"]),
            xytext=(6, 7),
            textcoords="offset points",
            fontsize=7,
        )

    ax.set_title("T7 End-to-End Cost vs. Test Accuracy")
    ax.set_xlabel("Total CPU Cost (ASR Cores + Sentiment Cores)")
    ax.set_ylabel("End-to-End Test Accuracy")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "plot3_t7_cost_accuracy_pareto.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    # Save calculated T7 results and Pareto configurations.
    df.to_csv(
        OUTPUT_DIR / "t7_results_with_accuracy.csv",
        index=False,
    )

    pareto.to_csv(
        OUTPUT_DIR / "t7_pareto_configurations.csv",
        index=False,
    )

    print("Created plot3_t7_cost_accuracy_pareto.png")
    print(f"Valid T7 configurations: {len(df)}")
    print(f"Pareto-optimal configurations: {len(pareto)}")

    print("\nPareto configurations:")
    print(
        pareto[
            [
                "ASR Variant",
                "Sentiment Variant",
                "Batch",
                "Cost",
                "accuracy",
                "SLO @ 0.20 RPS",
            ]
        ].to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():
    print("Loading T6 and T7 results...")

    t6 = load_t6()
    t7 = load_t7()

    print(f"T6 stage measurements: {len(t6)}")
    print(f"T7 end-to-end configurations: {len(t7)}")

    plot_accuracy_vs_p95(t6)
    plot_accuracy_vs_throughput(t6)
    plot_t7_pareto(t7)

    print("\nAll plots saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
