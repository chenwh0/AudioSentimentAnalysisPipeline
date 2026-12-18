# Milestone 2 Report: Speech-to-Sentiment Serving Pipeline

**Dataset:** `DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb` (HF revision `554ad4367e98b7c6f4d4d9756dc6bbdf345e042e`)  
**Pipeline:** Stage 1 (ASR) -> Stage 2 (Text Sentiment Classification)  
**Target Classes:** `Negative`, `Neutral`, `Positive`  
**Calibrated SLO:** `p95 <= 55,111.72 ms` (~55.11 s) | **Tested Target Rate:** up to `0.20 RPS`

---

## Executive Summary & Deployment Recommendation

We evaluated a two-stage speech sentiment pipeline (4 ASR variants x 4 Sentiment variants) across offline accuracy, online label-free assertions, per-stage resource sweeps (96 configurations), and end-to-end load testing (24 completed + 1 partial online configurations out of 48 planned in `t7/profile_all.sh`, alongside complete 16/16 offline test-slice and gold-input ablation evaluations in `t1`).

- **Recommended Deployment Configuration (at 0.20 RPS):**
  - **ASR Stage:** `avent-iq-whisper` (`AventIQ-AI/whisper-audio-to-text`), **4 CPU cores**, **batch size = 4**, 1 replica
  - **Sentiment Stage:** `cardiffnlp` (`cardiffnlp/twitter-roberta-base-sentiment-latest`), **2 CPU cores**, **batch size = 4**, 1 replica
  - **Total Cost:** **6 CPU cores**
  - **Observed Performance at 0.20 RPS:** **p50 = 4.00 s**, **p95 = 4.99 s** (11x below the 55.11 s SLO), **p99 = 6.00 s**, **0% errors**
  - **Offline Test-Slice Quality (n = 1,500):** **Macro-F1 = 0.5958** (**Accuracy = 69.60%**), virtually identical to pseudo-gold (`0.5937`, gap `-0.0021`)

*Note on `whisper-tiny-onnx + cardiffnlp`:* This pairing achieves the highest offline Macro-F1 (`0.6056`, 70.67% accuracy), but T6 single-stage profiling shows `whisper-tiny-onnx` requires **8 CPU cores** to sustain `0.20 RPS` within the 55.11 s SLO (`p95 = 13.68 s` at `b=4`, whereas 1–2 cores fail at all tested rates and 4 cores max out at `0.15 RPS` with `p95 = 52.67 s`). Deploying `whisper-tiny-onnx + cardiffnlp` at `0.20 RPS` would therefore require ~10 total CPU cores (`8c ASR + 2c Sentiment`), trading +67% compute cost for +0.0098 Macro-F1.

---

## T0. Baseline Characterization & Saturation Behavior

Single-replica baseline and saturation experiments were conducted using the open-loop load generator (`t5/load_generator.py`) with 1 CPU core per service (`docker-compose.yaml`) over 1,800-second runs per rate (`t5/t0_experiments.sh`, `workers=4`):

| Target Rate (RPS) | Submitted / Successful | Failed | p50 E2E (ms) | p95 E2E (ms) | p99 E2E (ms) | ASR p95 (ms) | Sent p95 (ms) | Dispatch Lag p95 (ms) | p95 RTF | Meets SLO (55.11 s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **0.005** (baseline) | 9 / 9 | 0 | 4,476.78 | **27,555.86** | 34,210.84 | 25,353.19 | 2,202.05 | 0.70 | 1.36 | Yes |
| 0.01 | 18 / 18 | 0 | 3,523.83 | 17,533.46 | 31,884.70 | 16,156.30 | 1,639.86 | 0.53 | 1.07 | Yes |
| 0.02 | 36 / 36 | 0 | 5,811.67 | 12,959.34 | 28,524.60 | 11,674.76 | 1,750.83 | 0.40 | 1.01 | Yes |
| 0.03 | 54 / 54 | 0 | 5,523.39 | 13,006.02 | 26,820.29 | 11,834.76 | 1,874.80 | 0.42 | 1.02 | Yes |
| 0.04 | 72 / 72 | 0 | 5,712.31 | 15,139.78 | 32,989.27 | 14,088.96 | 1,481.50 | 1.06 | 1.67 | Yes |
| 0.05 | 90 / 90 | 0 | 6,016.79 | 21,964.11 | 32,199.26 | 20,501.81 | 2,122.10 | 0.43 | 2.97 | Yes |
| 0.08 | 144 / 144 | 0 | 6,314.99 | 33,712.11 | 40,099.91 | 31,655.61 | 2,435.34 | 0.41 | 4.51 | Yes |
| 0.10 | 180 / 180 | 0 | 7,945.14 | 42,590.65 | 55,694.11 | 39,008.23 | 3,343.61 | 2,590.06 | 6.78 | Yes |
| **0.12** | 216 / 216 | 0 | 146,480.83 | **217,158.67** | 229,707.20 | 65,077.19 | 5,507.94 | 183,827.65 | 43.82 | **No** |
| 0.16 | 288 / 288 | 0 | 328,764.54 | 522,571.60 | 629,456.45 | 69,644.64 | 5,582.52 | 490,787.33 | 99.45 | **No** |
| 0.20 | 360 / 360 | 0 | 622,880.53 | 1,231,879.53 | 1,265,050.38 | 67,836.60 | 5,716.10 | 1,206,832.47 | 219.54 | **No** |

*(Note: `baseline/metadata.json` did not record which ASR/Sentiment variant was active during the T0 sweep; transcripts in `results.csv` are lowercase without punctuation. Client thread-pool `workers=4` added dispatch queueing once saturation began at 0.12 RPS, though `pipeline_latency_p95 = 69,113.14 ms` already exceeded the 55.11 s SLO even without dispatch lag.)*

---

## T1. Evaluation Harness, Metrics, Baseline & Assertions

### 1.1 Dataset Splits & Versioning
From `DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb` (revision `554ad4367e98b7c6f4d4d9756dc6bbdf345e042e`), samples labeled `Disagreement` or `<mixed>` were removed, leaving **3,426** samples. Using `seed = 8001` (`np.random.default_rng(8001)` and stratified `train_test_split`), splits were saved with exact IDs (`t1/t1_outputs/slice_ids.json`, `t1/dataset_config.json`):
- **Development slice:** 500 samples (368 Neutral, 108 Positive, 24 Negative)
- **Test slice:** 1,500 samples (1,104 Neutral [73.60%], 322 Positive [21.47%], 74 Negative [4.93%])
- **Load pool:** 1,426 samples (1,049 Neutral, 307 Positive, 70 Negative), stored in deterministic permutation order in `load_pool/load_pool_ordered.parquet`.

Pseudo-gold reference transcripts were generated using `openai/whisper-large-v3`.

### 1.2 Label Mapping & Dev-Slice Threshold Tuning
- `cardiffnlp`: native 3-class labels (`Negative`, `Neutral`, `Positive`).
- `tabularisai`: 5-class mapping (`very negative`/`negative` -> `Negative`, `neutral` -> `Neutral`, `positive`/`very positive` -> `Positive`).
- `siebert` & `distilbert` (binary Positive/Negative classifiers): predictions with softmax confidence `< tau` are mapped to `Neutral`. Sweeping `tau in [0.50, 0.99]` (step `0.01`) on `development_slice` (using `pseudo_gold` transcripts) selected **`tau = 0.99`** for both (`siebert` dev Macro-F1 = `0.3665`, `distilbert` dev Macro-F1 = `0.4875`).

### 1.3 Offline Metrics on the Test Slice (n = 1,500)

#### Trivial Baseline (Always Predict `Neutral`)
- **Accuracy:** `0.7360` (73.60%)
- **Macro-F1:** `0.2826` (`P/R/F1`: Negative `0/0/0`, Neutral `0.7360 / 1.0000 / 0.8479`, Positive `0/0/0`)
Because 73.60% of `test_slice` is `Neutral`, raw accuracy strongly favors trivial majority collapse, making **Macro-F1** the primary offline accuracy metric.

#### ASR Test-Slice Corpus WER & Offline Latency
Evaluated against `pseudo_gold_transcript` (lowercased, punctuation stripped) in `t1/t1_outputs/asr_test_wer.csv` and `t1.ipynb`:

| ASR Variant | Test Corpus WER | Offline p50 (ms) | Offline p95 (ms) | Offline p99 (ms) | Mean RTF | p95 RTF |
|---|---:|---:|---:|---:|---:|---:|
| `whisper-tiny-onnx` | **0.1416** | 7,048.2 | 20,925.9 | 31,997.0 | 1.1208 | 1.9433 |
| `avent-iq-whisper` | 0.2096 | 33,704.3 | 37,921.0 | 47,002.0 | 5.1842 | 8.3661 |
| `whisper-tiny` | 0.2619 | 1,144.2 | 2,682.1 | 13,576.0 | 0.2020 | 0.2794 |
| `s2t-small-librispeech` | 0.6792 | 727.5 | 3,608.3 | 4,400.5 | 0.1430 | 0.4453 |

#### End-to-End Offline Accuracy & Gold-Input Ablation (`test_slice`, n = 1,500)
From `t1/t1_outputs/offline_accuracy_and_ablation.csv`:

| Sentiment Model | ASR Variant | Accuracy | Macro-F1 | F1 (Neg / Neu / Pos) | Gold Macro-F1 Gap (`gold - pipe`) |
|---|---|---:|---:|---|---:|
| **BASELINE** | N/A | 0.7360 | 0.2826 | 0.0000 / 0.8479 / 0.0000 | — |
| `cardiffnlp` | `pseudo_gold` | 0.6853 | 0.5937 | 0.3516 / 0.7504 / 0.6792 | 0.0000 |
| `cardiffnlp` | `whisper-tiny-onnx` | **0.7067** | **0.6056** | 0.3393 / 0.7732 / 0.7042 | **-0.0119** |
| `cardiffnlp` | `avent-iq-whisper` | 0.6960 | 0.5958 | 0.3505 / 0.7660 / 0.6710 | -0.0021 |
| `cardiffnlp` | `whisper-tiny` | 0.6967 | 0.5956 | 0.3373 / 0.7664 / 0.6831 | -0.0019 |
| `cardiffnlp` | `s2t-small-librispeech` | 0.6933 | 0.5765 | 0.2925 / 0.7722 / 0.6648 | +0.0172 |
| `distilbert` | `pseudo_gold` | 0.5240 | 0.4602 | 0.2556 / 0.5730 / 0.5520 | 0.0000 |
| `distilbert` | `whisper-tiny-onnx` | 0.5333 | 0.4690 | 0.2697 / 0.5859 / 0.5514 | -0.0088 |
| `distilbert` | `whisper-tiny` | 0.5300 | 0.4589 | 0.2390 / 0.5843 / 0.5535 | +0.0013 |
| `distilbert` | `avent-iq-whisper` | 0.5073 | 0.4412 | 0.2298 / 0.5627 / 0.5311 | +0.0190 |
| `distilbert` | `s2t-small-librispeech` | 0.5087 | 0.4369 | 0.2004 / 0.5888 / 0.5216 | +0.0233 |
| `tabularisai` | `pseudo_gold` | 0.3567 | 0.3418 | 0.1734 / 0.3446 / 0.5074 | 0.0000 |
| `tabularisai` | `s2t-small-librispeech` | 0.3473 | 0.3362 | 0.1563 / 0.3490 / 0.5034 | +0.0056 |
| `tabularisai` | `avent-iq-whisper` | 0.3520 | 0.3361 | 0.1737 / 0.3585 / 0.4761 | +0.0057 |
| `tabularisai` | `whisper-tiny` | 0.3500 | 0.3356 | 0.1679 / 0.3343 / 0.5047 | +0.0062 |
| `tabularisai` | `whisper-tiny-onnx` | 0.3413 | 0.3304 | 0.1711 / 0.3153 / 0.5047 | +0.0114 |
| `siebert` | `pseudo_gold` | 0.3407 | 0.3149 | 0.2126 / 0.2579 / 0.4743 | 0.0000 |
| `siebert` | `avent-iq-whisper` | 0.3447 | 0.3208 | 0.2143 / 0.2749 / 0.4733 | -0.0059 |
| `siebert` | `s2t-small-librispeech` | 0.3273 | 0.3108 | 0.1848 / 0.2741 / 0.4735 | +0.0041 |
| `siebert` | `whisper-tiny` | 0.3340 | 0.3092 | 0.2056 / 0.2584 / 0.4637 | +0.0057 |
| `siebert` | `whisper-tiny-onnx` | 0.3313 | 0.3060 | 0.1959 / 0.2419 / 0.4803 | +0.0089 |

### 1.4 Online Assertions & Agreement with True Accuracy
Three label-free assertions were implemented and evaluated (`t1/t1_outputs/test_slice_combined_evaluation.csv`):
- **A1 (Non-empty/Non-trivial Transcript):** `word_count >= 2`
- **A2 (Plausible Speaking Rate):** `0.5 <= word_count / audio_duration <= 5.0` words/sec
- **A3 (Classifier Confidence):** `confidence >= t_opt`, where `t_opt` was tuned per `(sentiment, asr)` pair on `development_slice` over `t in [0.05, 0.95]` maximizing balanced accuracy of predicting correctness.

Results on `test_slice` (16 full-pipeline pairs):
- **A1 pass rate:** `1.0000` across all 16 pairs on `test_slice` (`0.9997` for `whisper-tiny` across the full 3,426 corpus due to 1 hallucinated Chinese-character loop without spaces).
- **A2 pass rate:** `0.9793` (`whisper-tiny-onnx`), `0.9627` (`whisper-tiny`), `0.9560` (`avent-iq-whisper`), `0.9007` (`s2t-small-librispeech`).
- **A3 pass rate:** `1.0000` for all `distilbert` and `siebert` pairs (because dev tuning selected `t_opt = 0.05`, giving 0.5000 balanced accuracy on dev), `0.5900–0.7747` for `cardiffnlp` (`t_opt = 0.60–0.70`), and `0.1640–0.7127` for `tabularisai` (`t_opt = 0.50–0.80`).
- **Does assertion pass rate track true accuracy / rank configurations the same way? No.**
  - Macro-F1 vs. Overall Assertion Pass Rate (`A1 & A2 & A3`): Pearson `r = -0.0194 (p = 0.9432)`, Spearman `rho = -0.2625 (p = 0.3259)`, Kendall `tau = -0.1865 (p = 0.3200)`.
  - Accuracy vs. Overall Assertion Pass Rate: Pearson `r = 0.0244 (p = 0.9286)`, Spearman `rho = -0.1844 (p = 0.4943)`, Kendall `tau = -0.1017 (p = 0.5875)`.
  - `distilbert` and `siebert` rank **1–8** by overall assertion pass rate (`90.1%–97.9%`) due to `t_opt = 0.05`, whereas `cardiffnlp` (the true top-performing family, Rank **1–4** in Macro-F1 at `0.5765–0.6056`) ranks **9–13** by assertion pass rate (`57.9%–74.3%`). High assertion pass rate reflects structural well-formedness and permissive thresholds rather than semantic label accuracy.

*(Note: Milestone 1 configuration comparison is omitted in `t1.ipynb`; in Milestone 1 workspace logs `results/model_cpu_benchmark.csv`, only latency/throughput were recorded and 3 ASR models had failed runs.)*

---

## T2. Model Variants & Registry

All 8 variants (4 ASR, 4 Sentiment) were downloaded from Hugging Face with pinned commit SHAs and stored in the MinIO/Silo `model-registry` bucket (`t2/metadata.json`):

| Stage | Variant Name | Source | Version (Commit SHA) | Size on Disk (MB) | Offline Test Metric |
|---|---|---|---|---:|---:|
| ASR | `whisper-tiny-onnx` | `onnx-community/whisper-tiny.en` | `794207fec276...` | 1,350.15 | WER = 0.1416 |
| ASR | `avent-iq-whisper` | `AventIQ-AI/whisper-audio-to-text` | `8d9feea90b48...` | 140.31 | WER = 0.2096 |
| ASR | `whisper-tiny` | `openai/whisper-tiny` | `169d4a4341b3...` | 580.65 | WER = 0.2619 |
| ASR | `s2t-small-librispeech` | `facebook/s2t-small-librispeech-asr` | `256e91a603c0...` | 348.96 | WER = 0.6792 |
| Sentiment | `cardiffnlp` | `cardiffnlp/twitter-roberta-base-sentiment-latest` | `3216a57f2a0d...` | 954.87 | Macro-F1 = 0.5937 |
| Sentiment | `distilbert` | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | `714eb0fa89d2...` | 1,278.59 | Macro-F1 = 0.4602 |
| Sentiment | `tabularisai` | `tabularisai/multilingual-sentiment-analysis` | `eea032081f8d...` | 520.00 | Macro-F1 = 0.3418 |
| Sentiment | `siebert` | `siebert/sentiment-roberta-large-english` | `74cea614e245...` | 4,072.68 | Macro-F1 = 0.3149 |


---

## T3 & T4. Service Architecture, Kubernetes Deployment & Monitoring

- **Model Server (`t3/Dockerfile`, `t3/server.py`):**
  - Parameterized CPU-only PyTorch 2.5.1 container (`SERVICE_TYPE=asr|sentiment`), downloading the selected variant from MinIO at startup via `ASR_MODEL_VARIANT` / `SENTIMENT_MODEL_VARIANT`.
  - Dynamic batching via `BatchProcessor` (`BATCH_SIZE`, `BATCH_TIMEOUT_MS=100`, `MAX_QUEUE_SIZE=1000`).
  - gRPC unary-unary endpoint (`/model.Model/Predict` on port `50051`) returning `_queue_ms`, `_inference_ms`, and `_server_ms` alongside predictions.
  - Prometheus `/metrics` endpoint on port `8000`: `model_requests_total`, `model_request_latency_seconds`, `model_queue_length`, `model_current_batch_size`, and `model_assertions_total{result="pass"|"fail"}`.
  - *Closed-loop T3 concurrency test (`t3/run_load_test.py`, n = 1,426 load_pool requests):* 1 worker (`25,604s`, 0 fail, p95 `29.50s`), 2 workers (`21,389s`, 0 fail, p95 `55.07s`), 4 workers (`20,082s`, 0 fail, p95 `195.11s`), 8 workers (`160` failed, p95 `286.37s`), 16 workers (`680` failed, p95 `281.10s`).
- **Kubernetes & Monitoring (`t4/k3s/app.yaml`, `t4/scale.sh`, `t4/monitoring-values.yaml`, `t4/t4-grafana.json`):**
  - Separate `asr` and `sentiment` Deployments and Services with explicit CPU/memory requests (`500m`/`2Gi`) and limits (`1`/`4Gi`), variant selection via `milestone2-config` ConfigMap, and MinIO credentials via `silo-credentials` Secret.
  - Scripted scaling via `t4/scale.sh` (`kubectl scale deployment/$STAGE --replicas=$REPLICAS` + rollout verification).
  - Grafana dashboard (`t4-grafana.json`) tracking p50/p95/p99 latency, throughput, queue length, CPU usage, and assertion pass rate per stage.

---

## T5. Open-Loop Load Generator & SLA Calibration

`t5/load_generator.py` implements an open-loop arrival schedule (`scheduled_at = start + submitted * (1/rate)`) drawing deterministically from `load_pool/load_pool_ordered.parquet` and recording `end_to_end_latency_ms = completed_at - scheduled_at` so queueing delay is never hidden.

- **SLO Calibration:** Baseline single-replica `0.005 RPS` run yielded `p95 = 27,555.86 ms` (`p95 RTF = 1.36`). Applying the `2x` rule gives **`SLO = 55,111.72 ms`** (~55.11 s).
- **Target Rate Justification:** In the T0 sweep (Section T0), a single 1-core replica stays within the 55.11 s SLO up to `0.10 RPS` (`p95 = 42.59 s`) and collapses at `0.12 RPS` (`pipeline_p95 = 69.11 s`, `e2e_p95 = 217.16 s`). Targeting **`0.15–0.20 RPS`** therefore requires scaling CPU resources/replicas beyond a single 1-core replica.

---

## T6. Per-Stage Profiling Results & Bottleneck Analysis

Each stage was profiled across **4 variants x 4 CPU configs (`1, 2, 4, 8` cores, `replicas=1`) x 3 batch sizes (`1, 4, 8`)** = **96 configurations** (384 rate experiments across `0.05, 0.10, 0.15, 0.20 RPS`, 120s each, `SLO = 55,111.72 ms`). Sentiment runs reused cached transcripts generated once from `s2t-small-librispeech` (`t6/profiles/cache/asr_transcripts.json`, 1,426 transcripts).

### 6.1 Per-Stage Profiling Summary (`t6/t6_report.csv`)

#### ASR Stage (48 Configurations; Cost = Replicas x Cores/Replica)
| Variant | Batch | Cores (Cost) | p50 (ms) | p95 (ms) | p99 (ms) | Max TP Meeting SLO (RPS) | Test WER | Dominant Latency Component (p95 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `s2t-small-librispeech` | 1 | 1 / 2 / 4 / 8 | 31,520 / 1,523 / 1,040 / 1,063 | 38,266 / 6,970 / 3,952 / 3,592 | 40,276 / 10,446 / 7,289 / 7,025 | 0.20 / 0.20 / 0.20 / 0.20 | 0.6792 | Queue (33,251) @1c; Inference (2,865–3,979) @2–8c |
| `s2t-small-librispeech` | 4 | 1 / 2 / 4 / 8 | 35,360 / 1,570 / 1,165 / 1,154 | 53,047 / 7,973 / 4,026 / 3,754 | 57,448 / 10,788 / 7,372 / 7,077 | 0.10 / 0.20 / 0.20 / 0.20 | 0.6792 | Inference (2,952–41,582) |
| `s2t-small-librispeech` | 8 | 1 / 2 / 4 / 8 | 34,383 / 1,570 / 1,154 / 1,113 | 52,197 / 7,357 / 3,937 / 3,812 | 56,597 / 10,085 / 7,203 / 7,140 | 0.10 / 0.20 / 0.20 / 0.20 | 0.6792 | Inference (2,890–41,716) |
| `avent-iq-whisper` | 1 | 1 / 2 / 4 / 8 | — / 40,575 / 3,453 / 1,920 | — / 45,398 / 10,330 / 7,409 | — / 45,400 / 12,085 / 10,236 | 0.00 / 0.15 / 0.20 / 0.20 | 0.2096 | Queue (38,724) @2c; Inference (4,425–5,817) @4–8c |
| `avent-iq-whisper` | 4 | 1 / 2 / 4 / 8 | — / 19,321 / 3,586 / 2,015 | — / 31,536 / 12,089 / 8,977 | — / 31,893 / 13,337 / 11,043 | 0.00 / 0.10 / 0.20 / 0.20 | 0.2096 | Inference (4,385–23,424) |
| `avent-iq-whisper` | 8 | 1 / 2 / 4 / 8 | — / 20,458 / 3,643 / 2,009 | — / 32,242 / 12,212 / 9,294 | — / 32,330 / 13,800 / 11,229 | 0.00 / 0.10 / 0.20 / 0.20 | 0.2096 | Inference (4,401–23,458) |
| `whisper-tiny` | 1 | 1 / 2 / 4 / 8 | 26,426 / 15,421 / 5,955 / 1,502 | 52,050 / 22,218 / 8,663 / 3,608 | 52,469 / 22,257 / 8,889 / 3,819 | 0.05 / 0.10 / 0.20 / 0.20 | 0.2619 | Inference (3,602–43,925) |
| `whisper-tiny` | 4 | 1 / 2 / 4 / 8 | 20,603 / 34,377 / 6,440 / 1,557 | 35,433 / 49,805 / 11,106 / 3,109 | 36,253 / 52,212 / 13,143 / 3,590 | 0.05 / 0.15 / 0.20 / 0.20 | 0.2619 | Inference (3,002–32,599) |
| `whisper-tiny` | 8 | 1 / 2 / 4 / 8 | 30,471 / 22,117 / 6,107 / 1,463 | 53,799 / 38,374 / 12,568 / 3,077 | 54,099 / 42,908 / 14,414 / 3,339 | 0.05 / 0.15 / 0.20 / 0.20 | 0.2619 | Inference (2,971–42,421) |
| `whisper-tiny-onnx` | 1 | 1 / 2 / 4 / 8 | — / — / 34,580 / 13,009 | — / — / 46,968 / 17,456 | — / — / 49,345 / 18,339 | 0.00 / 0.00 / 0.10 / 0.20 | 0.1416 | Queue (12,448–32,751) @4–8c |
| `whisper-tiny-onnx` | 4 | 1 / 2 / 4 / 8 | — / — / 36,761 / 8,831 | — / — / 52,669 / 13,678 | — / — / 55,305 / 13,846 | 0.00 / 0.00 / 0.15 / 0.20 | 0.1416 | Inference (11,520–35,762) |
| `whisper-tiny-onnx` | 8 | 1 / 2 / 4 / 8 | — / — / 35,846 / 8,391 | — / — / 51,423 / 13,261 | — / — / 55,956 / 13,563 | 0.00 / 0.00 / 0.15 / 0.20 | 0.1416 | Inference (10,060–38,254) |

#### Sentiment Stage (48 Configurations; All Hit Max Tested 0.20 RPS Meeting SLO)
| Variant | Batch | Cores (Cost) | p50 (ms) at 0.20 RPS | p95 (ms) at 0.20 RPS | p99 (ms) at 0.20 RPS | Window Acc (%) | Offline Gold F1 | Dominant Component |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `cardiffnlp` | 1 | 1 / 2 / 4 / 8 | 989 / 585 / 288 / 101 | 2,216 / 981 / 665 / 190 | 3,677 / 1,757 / 854 / 292 | 74.66 | 0.5937 | Inference (184–2,196 ms) |
| `cardiffnlp` | 4 | 1 / 2 / 4 / 8 | 1,791 / 585 / 310 / 229 | 4,228 / 1,143 / 590 / 314 | 5,007 / 1,649 / 980 / 478 | 74.66 | 0.5937 | Inference (208–4,122 ms) |
| `cardiffnlp` | 8 | 1 / 2 / 4 / 8 | 1,238 / 586 / 288 / 195 | 1,960 / 1,259 / 788 / 318 | 3,222 / 2,137 / 1,008 / 457 | 74.66 | 0.5937 | Inference (212–1,853 ms) |
| `distilbert` | 1 | 1 / 2 / 4 / 8 | 886 / 388 / 97 / 37 | 1,386 / 594 / 196 / 95 | 2,309 / 749 / 346 / 156 | 36.81 | 0.4602 | Inference (88–1,380 ms) |
| `distilbert` | 4 | 1 / 2 / 4 / 8 | 791 / 292 / 212 / 142 | 1,577 / 573 / 318 / 202 | 2,130 / 817 / 402 / 272 | 36.81 | 0.4602 | Inference @1–4c; Queue (100 ms) @8c |
| `distilbert` | 8 | 1 / 2 / 4 / 8 | 790 / 384 / 206 / 211 | 1,824 / 570 / 472 / 293 | 2,582 / 897 / 503 / 333 | 36.81 | 0.4602 | Inference (187–1,626 ms) |
| `tabularisai` | 1 | 1 / 2 / 4 / 8 | 687 / 280 / 191 / 42 | 1,529 / 683 / 302 / 180 | 1,819 / 916 / 385 / 259 | 50.70 | 0.3418 | Inference (174–1,523 ms) |
| `tabularisai` | 4 | 1 / 2 / 4 / 8 | 690 / 343 / 197 / 161 | 1,174 / 575 / 303 / 231 | 2,576 / 979 / 536 / 260 | 50.70 | 0.3418 | Inference (125–1,068 ms) |
| `tabularisai` | 8 | 1 / 2 / 4 / 8 | 892 / 296 / 214 / 141 | 1,978 / 496 / 516 / 302 | 2,376 / 953 / 586 / 345 | 50.70 | 0.3418 | Inference (195–1,872 ms) |
| `siebert` | 1 | 1 / 2 / 4 / 8 | 3,936 / 1,445 / 774 / 187 | 10,828 / 2,884 / 1,614 / 494 | 11,735 / 5,277 / 2,754 / 941 | 43.75 | 0.3149 | Inference (487–6,849 ms) |
| `siebert` | 4 | 1 / 2 / 4 / 8 | 33,489 / 1,499 / 807 / 353 | 50,274 / 3,065 / 2,151 / 787 | 51,582 / 5,171 / 2,961 / 948 | 43.75 | 0.3149 | Queue (30,185) @1c; Inference @2–8c |
| `siebert` | 8 | 1 / 2 / 4 / 8 | 4,392 / 1,588 / 781 / 293 | 13,186 / 2,985 / 1,467 / 584 | 14,524 / 5,293 / 2,867 / 820 | 43.75 | 0.3149 | Inference (479–6,583 ms) |

*(Note: Window accuracy in T6 reflects the 24-sample slice served during the 120 s run at 0.20 RPS rather than the 1,500-sample test slice; offline accuracy is reported on `test_slice` in T1.)*

### 6.2 Latency Decomposition & Bottleneck Identification
- **Bottleneck Stage:** **ASR is the primary bottleneck**, consuming **~80–97%** of total pipeline latency (e.g., 3–53 s p95 at 1–4 cores vs. 0.1–4.2 s for Sentiment).
- **Queueing vs. Inference vs. Network/Serialization:**
  - **Network/serialization** is negligible (`5–102 ms` p95 across passing runs, <1% of end-to-end latency).
  - **Inference time** dominates when arrival rate is below service capacity (e.g., `avent-iq-whisper` at `b=4, c=4, 0.20 RPS`: Inference p95 = `5,955 ms`, Queueing p95 = `3,497 ms`, Network p95 = `7.5 ms`).
  - **Queueing time** explodes once arrival rate approaches/exceeds per-core service rate (e.g., `avent-iq-whisper` at `b=1, c=2, 0.15 RPS`: Queueing p95 = `38,724 ms` vs. Inference p95 = `15,688 ms`; `whisper-tiny-onnx` at `b=1, c=4, 0.10 RPS`: Queueing p95 = `32,751 ms` vs. Inference p95 = `24,986 ms`).
  - **Batching trade-off:** `BATCH_TIMEOUT_MS = 100 ms` adds ~`100 ms` floor to queueing p50/p95 for `b=4, 8` at low rates, which is negligible for ASR (`>1 s`) and helps throughput only when requests arrive within the 100 ms window (for Sentiment at `0.20 RPS`, batch=1 often has lower latency because inter-arrival time is 5 seconds).

---

## T7. End-to-End Configuration Analysis

`t7/profile_all.sh` ran online open-loop evaluations on `test_slice` (120 s per rate across `0.05, 0.10, 0.15, 0.20 RPS`, `SLO = 55,111.72 ms`). **24 configurations completed** (+ 1 partial up to `0.15 RPS`), all at **Cost = 6 CPU cores** (`b=4`, `(ac=2, sc=4)` and `(ac=4, sc=2)`). Offline full 16-config + 4 gold-ablation numbers on all 1,500 `test_slice` samples are in Section 1.3.

### Completed End-to-End Online Configurations (`t7/t7_report_end_to_end.csv`)

| ASR Variant | Sentiment Variant | Batch | ASR / Sent Cores (Cost) | Max TP Meeting SLO (RPS) | p50 @ Max SLO (ms) | p95 @ Max SLO (ms) | p99 @ Max SLO (ms) | p95 @ 0.20 RPS (ms) | SLO @ 0.20 RPS | Offline Macro-F1 (n=1500) |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `avent-iq-whisper` | `cardiffnlp` | 4 | 2 / 4 (6) | 0.15 | 11,082.4 | 14,357.5 | 16,829.5 | 58,148.0 | No | 0.5958 |
| **`avent-iq-whisper`** | **`cardiffnlp`** | **4** | **4 / 2 (6)** | **0.20** | **3,998.9** | **4,990.3** | **6,000.0** | **4,990.3** | **Yes** | **0.5958** |
| `avent-iq-whisper` | `cardiffnlp` | 4 | 4 / 4 (8) | 0.20 | — | 4,726.4 | — | 4,726.4 | Yes | 0.5958 |
| `avent-iq-whisper` | `distilbert` | 4 | 2 / 4 (6) | 0.15 | 13,987.4 | 24,624.0 | 25,863.8 | 70,422.7 | No | 0.4412 |
| `avent-iq-whisper` | `distilbert` | 4 | 4 / 2 (6) | 0.20 | 3,892.6 | 4,577.3 | 6,825.2 | 4,577.3 | Yes | 0.4412 |
| `avent-iq-whisper` | `distilbert` | 4 | 4 / 4 (8) | 0.20 | — | 4,655.9 | — | 4,655.9 | Yes | 0.4412 |
| `avent-iq-whisper` | `siebert` | 4 | 2 / 4 (6) | 0.15 | 16,388.7 | 26,343.1 | 28,730.5 | 68,249.4 | No | 0.3208 |
| `avent-iq-whisper` | `siebert` | 4 | 4 / 2 (6) | 0.20 | 4,544.0 | 9,903.0 | 10,100.3 | 9,903.0 | Yes | 0.3208 |
| `avent-iq-whisper` | `siebert` | 4 | 4 / 4 (8) | 0.20 | — | 5,683.6 | — | 5,683.6 | Yes | 0.3208 |
| `avent-iq-whisper` | `tabularisai` | 4 | 2 / 4 (6) | 0.15 | 13,888.0 | 23,352.9 | 25,743.8 | 65,651.9 | No | 0.3361 |
| `avent-iq-whisper` | `tabularisai` | 4 | 4 / 2 (6) | 0.20 | 3,729.9 | 4,772.0 | 5,634.6 | 4,772.0 | Yes | 0.3361 |
| `avent-iq-whisper` | `tabularisai` | 4 | 4 / 4 (8) | 0.20 | — | 4,387.6 | — | 4,387.6 | Yes | 0.3361 |
| `s2t-small-librispeech` | `cardiffnlp` | 4 | 2 / 4 (6) | 0.20 | 2,258.3 | 13,952.2 | 15,503.6 | 13,952.2 | Yes | 0.5765 |
| `s2t-small-librispeech` | `cardiffnlp` | 4 | 4 / 2 (6) | 0.20 | 2,190.0 | 10,808.4 | 11,680.9 | 10,808.4 | Yes | 0.5765 |
| `s2t-small-librispeech` | `cardiffnlp` | 4 | 4 / 4 (8) | 0.20 | — | 12,209.8 | — | 12,209.8 | Yes | 0.5765 |
| `s2t-small-librispeech` | `distilbert` | 4 | 2 / 4 (6) | 0.20 | 2,290.5 | 13,268.0 | 15,311.9 | 13,268.0 | Yes | 0.4369 |
| `s2t-small-librispeech` | `distilbert` | 4 | 4 / 2 (6) | 0.20 | 1,898.7 | 10,419.7 | 11,682.5 | 10,419.7 | Yes | 0.4369 |
| `s2t-small-librispeech` | `distilbert` | 4 | 4 / 4 (8) | 0.20 | — | 10,133.6 | — | 10,133.6 | Yes | 0.4369 |
| `s2t-small-librispeech` | `siebert` | 4 | 2 / 4 (6) | 0.20 | 2,674.6 | 15,499.4 | 16,935.8 | 15,499.4 | Yes | 0.3108 |
| `s2t-small-librispeech` | `siebert` | 4 | 4 / 2 (6) | 0.20 | 3,745.2 | 17,631.4 | 18,757.9 | 17,631.4 | Yes | 0.3108 |
| `s2t-small-librispeech` | `siebert` | 4 | 4 / 4 (8) | 0.20 | — | 12,546.7 | — | 12,546.7 | Yes | 0.3108 |
| `s2t-small-librispeech` | `tabularisai` | 4 | 2 / 4 (6) | 0.20 | 2,691.1 | 16,380.6 | 19,439.2 | 16,380.6 | Yes | 0.3362 |
| `s2t-small-librispeech` | `tabularisai` | 4 | 4 / 2 (6) | 0.20 | 1,940.4 | 11,522.7 | 12,754.5 | 11,522.7 | Yes | 0.3362 |
| `s2t-small-librispeech` | `tabularisai` | 4 | 4 / 4 (8) | 0.20 | — | 8,972.4 | — | 8,972.4 | Yes | 0.3362 |
| `whisper-tiny` | `cardiffnlp` | 4 | 2 / 4 (6) | 0.20 | 38,481.6 | 54,928.4 | 59,036.3 | 54,928.4 | Yes | 0.5956 |
| `whisper-tiny` | `cardiffnlp` | 4 | 4 / 2 (6) | 0.20 | — | 6,866.8 | — | 6,866.8 | Yes | 0.5956 |
| `whisper-tiny` | `cardiffnlp` | 4 | 4 / 4 (8) | 0.20 | — | 16,369.3 | — | 16,369.3 | Yes | 0.5956 |
| `whisper-tiny` | `distilbert` | 4 | 2 / 4 (6) | 0.15 | 24,831.1 | 34,080.0 | 37,067.1 | 62,291.8 | No | 0.4589 |
| `whisper-tiny` | `distilbert` | 4 | 4 / 2 (6) | 0.20 | — | 15,683.9 | — | 15,683.9 | Yes | 0.4589 |
| `whisper-tiny` | `distilbert` | 4 | 4 / 4 (8) | 0.20 | — | 6,350.7 | — | 6,350.7 | Yes | 0.4589 |
| `whisper-tiny` | `siebert` | 4 | 2 / 4 (6) | 0.20 | 29,944.9 | 42,010.9 | 45,126.7 | 42,010.9 | Yes | 0.3092 |
| `whisper-tiny` | `siebert` | 4 | 4 / 2 (6) | 0.20 | — | 8,227.6 | — | 8,227.6 | Yes | 0.3092 |
| `whisper-tiny` | `siebert` | 4 | 4 / 4 (8) | 0.20 | — | 7,744.8 | — | 7,744.8 | Yes | 0.3092 |
| `whisper-tiny` | `tabularisai` | 4 | 2 / 4 (6) | 0.15 | 25,848.6 | 36,373.4 | 36,709.3 | 69,315.7 | No | 0.3356 |
| `whisper-tiny` | `tabularisai` | 4 | 4 / 2 (6) | 0.20 | — | 11,885.1 | — | 11,885.1 | Yes | 0.3356 |
| `whisper-tiny` | `tabularisai` | 4 | 4 / 4 (8) | 0.20 | — | 7,826.5 | — | 7,826.5 | Yes | 0.3356 |
| `whisper-tiny-onnx` | `cardiffnlp` | 4 | 2 / 4 (6) | 0.00 | — | — | — | 210,961.1 | No | 0.6056 |
| `whisper-tiny-onnx` | `cardiffnlp` | 4 | 4 / 2 (6) | 0.15 | — | 47,257.8 | — | 62,128.3 | No | 0.6056 |
| `whisper-tiny-onnx` | `cardiffnlp` | 4 | 4 / 4 (8) | 0.15 | — | 43,067.8 | — | 62,434.4 | No | 0.6056 |
| `whisper-tiny-onnx` | `distilbert` | 4 | 2 / 4 (6) | 0.00 | — | — | — | 214,662.2 | No | 0.4690 |
| `whisper-tiny-onnx` | `distilbert` | 4 | 4 / 2 (6) | 0.15 | — | 54,634.4 | — | 67,145.3 | No | 0.4690 |
| `whisper-tiny-onnx` | `distilbert` | 4 | 4 / 4 (8) | 0.15 | — | 54,366.2 | — | 56,486.8 | No | 0.4690 |
| `whisper-tiny-onnx` | `siebert` | 4 | 2 / 4 (6) | 0.00 | — | — | — | 209,734.3 | No | 0.3060 |
| `whisper-tiny-onnx` | `siebert` | 4 | 4 / 2 (6) | 0.10 | — | 35,595.3 | — | 65,437.4 | No | 0.3060 |
| `whisper-tiny-onnx` | `siebert` | 4 | 4 / 4 (8) | 0.15 | — | 43,901.5 | — | 72,948.2 | No | 0.3060 |
| `whisper-tiny-onnx` | `tabularisai` | 4 | 2 / 4 (6) | 0.00 | — | — | — | 219,944.7 | No | 0.3304 |
| `whisper-tiny-onnx` | `tabularisai` | 4 | 4 / 2 (6) | 0.20 | — | 55,108.4 | — | 55,108.4 | Yes | 0.3304 |
| `whisper-tiny-onnx` | `tabularisai` | 4 | 4 / 4 (8) | 0.15 | — | 41,311.9 | — | 57,048.7 | No | 0.3304 |

### Gold-Input Ablation & Error Attribution (`t7/t7_report_gold_ablation.csv`)

| ASR Variant | Sentiment Variant | Batch | ASR Cores | Sentiment Cores | Cost | Max TP Meeting SLO | p50 @ Max SLO | p95 @ Max SLO | p99 @ Max SLO | p50 @ 0.20 RPS | p95 @ 0.20 RPS | p99 @ 0.20 RPS | Throughput @ 0.20 RPS | SLO @ 0.20 RPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| whisper-large-v3 (pseudo-gold) | cardiffnlp | 4 | 0 | 2.0 | 2.0 | 0.2 | 494.89 | 877.44 | 1043.84 | 494.89 | 877.44 | 1043.84 | 0.2 | True |
| whisper-large-v3 (pseudo-gold) | cardiffnlp | 4 | 0 | 4.0 | 4.0 | 0.2 | 293.45 | 586.5 | 593.04 | 293.45 | 586.5 | 593.04 | 0.2 | True |
| whisper-large-v3 (pseudo-gold) | cardiffnlp | 8 | 0 | 4.0 | 4.0 | 0.2 | 399.95 | 583.19 | 734.89 | 399.95 | 583.19 | 734.89 | 0.2 | True |
| whisper-large-v3 (pseudo-gold) | distilbert | 4 | 0 | 2.0 | 2.0 | 0.2 | 292.5 | 489.02 | 565.34 | 292.5 | 489.02 | 565.34 | 0.2 | True |
| whisper-large-v3 (pseudo-gold) | distilbert | 4 | 0 | 4.0 | 4.0 | 0.2 | 194.26 | 291.08 | 371.01 | 194.26 | 291.08 | 371.01 | 0.2 | True |
| whisper-large-v3 (pseudo-gold) | distilbert | 8 | 0 | 4.0 | 4.0 | 0.2 | 187.12 | 377.79 | 396.89 | 187.12 | 377.79 | 396.89 | 0.2 | True |
| whisper-large-v3 (pseudo-gold) | siebert | 4 | 0 | 2.0 | 2.0 | 0.2 | 1586.91 | 2469.83 | 3407.9 | 1586.91 | 2469.83 | 3407.9 | 0.2 | True |
| whisper-large-v3 (pseudo-gold) | siebert | 4 | 0 | 4.0 | 4.0 | 0.2 | 788.15 | 1376.0 | 1703.75 | 788.15 | 1376.0 | 1703.75 | 0.2 | True |
| whisper-large-v3 (pseudo-gold) | siebert | 8 | 0 | 4.0 | 4.0 | 0.2 | 739.9 | 1261.09 | 1520.34 | 739.9 | 1261.09 | 1520.34 | 0.2 | True |
| whisper-large-v3 (pseudo-gold) | tabularisai | 4 | 0 | 2.0 | 2.0 | 0.2 | 391.33 | 597.04 | 744.48 | 391.33 | 597.04 | 744.48 | 0.2 | True |
| whisper-large-v3 (pseudo-gold) | tabularisai | 4 | 0 | 4.0 | 4.0 | 0.2 | 190.43 | 303.45 | 367.31 | 190.43 | 303.45 | 367.31 | 0.2 | True |
| whisper-large-v3 (pseudo-gold) | tabularisai | 8 | 0 | 4.0 | 4.0 | 0.2 | 197.38 | 478.79 | 574.62 | 0.2 | 197.38 | 478.79 | 0.2 | True |


Comparing `pseudo_gold` (`whisper-large-v3`) against end-to-end ASR outputs on `test_slice` (Section 1.3):
- **Downstream Sentiment dominates total error:** Switching sentiment model changes Macro-F1 by **~0.27–0.30** (`cardiffnlp` `0.5765–0.6056` vs. `siebert` `0.3060–0.3208`), whereas switching ASR model changes Macro-F1 by only **~0.01–0.03** (`s2t-small-librispeech` loses at most `+0.0172` Macro-F1 with `cardiffnlp` and `+0.0233` with `distilbert` despite a 0.6792 WER).
- Remarkably, `cardiffnlp` with `whisper-tiny-onnx` (`0.6056`), `avent-iq-whisper` (`0.5958`), and `whisper-tiny` (`0.5956`) slightly outperforms `cardiffnlp + pseudo_gold` (`0.5937`, negative gap `-0.0019` to `-0.0119`).


### 7.3 Key Analytical Questions (T7)
1. **Do multiple configurations meet the SLA?**  
   **Yes.** At `0.20 RPS` and `SLO = 55.11 s`, **14 completed configurations** (at Cost = 6 cores) meet the SLA: all 4 `avent-iq-whisper` pairings with `(4c ASR, 2c Sent)`, all 8 `s2t-small-librispeech` pairings (`2c/4c` and `4c/2c`), plus `whisper-tiny + cardiffnlp (2c/4c)` (`54.93 s`) and `whisper-tiny + siebert (2c/4c)` (`42.01 s`). At `0.15 RPS`, **21 of the 25** tested configs meet the SLA.

2. **What makes one configuration "optimal", and does it depend on load?**  
   Optimality is multi-objective (accuracy, latency headroom, and cost) and **strongly load-dependent**:
   - At **0.05–0.15 RPS**, `avent-iq-whisper + cardiffnlp (2c/4c)` (`p95 = 14.36 s`) and `whisper-tiny + cardiffnlp (4c/2c)` (`p95 = 7.69 s`) both meet the SLO comfortably.
   - At **0.20 RPS**, `avent-iq-whisper + cardiffnlp (2c/4c)` violates the SLO (`p95 = 58.15 s`), whereas reallocating the exact same 6 cores to the bottleneck stage—`avent-iq-whisper + cardiffnlp (4c/2c)`—cuts p95 by **11.6x** to **`4.99 s`** and becomes the **Pareto-optimal choice at Cost = 6** (`Macro-F1 = 0.5958`).
   - If minimizing latency at Cost = 6 is prioritized over accuracy, `avent-iq-whisper + distilbert (4c/2c)` achieves `p95 = 4.58 s` (`Macro-F1 = 0.4412`).

3. **Does the upstream choice change the best downstream choice?**  
   - **By offline Macro-F1 (n = 1,500):** **No**—`cardiffnlp` is strictly best across every ASR variant (`0.5765–0.6056` vs. `<=0.4690` for all others).
   - **Under SLA & latency constraints:** **Yes, operationally.** When upstream ASR is slow or under-provisioned (`whisper-tiny` at 2 cores, `asr_p95 = 54.18 s` at 0.20 RPS), almost no latency budget remains for Sentiment (`cardiffnlp` barely passes at `54.93 s`, while `distilbert`/`tabularisai` exceeded 60 s in those runs due to ASR queueing variance). Choosing a faster ASR (`avent-iq-whisper` at 4 cores, `asr_p95 = 4.26 s`) preserves >50 s of SLO headroom, allowing any downstream sentiment model (including `siebert` at `5.12 s` sentiment p95) to run well below the SLO.

---

## Deliverable Artifacts & Plots

- **Per-Stage Profiling Table (T6):** [t6_report.csv](file:///c:/Users/chenw/Milestone2/t6/t6_report.csv)
- **End-to-End Summary Table (T7):** [t7_summary.csv](file:///C:/Users/chenw/.gemini/antigravity/brain/b497233a-989d-4890-b6f1-be1bffc187c7/deliverables/t7_summary.csv)
- **Plot 1 — Accuracy vs. p95 Latency per Variant:** [plot1_accuracy_vs_p95_latency.png](file:///C:/Users/chenw/.gemini/antigravity/brain/b497233a-989d-4890-b6f1-be1bffc187c7/deliverables/plot1_accuracy_vs_p95_latency.png)
- **Plot 2 — Accuracy vs. Max Throughput per Variant:** [plot2_accuracy_vs_max_throughput.png](file:///C:/Users/chenw/.gemini/antigravity/brain/b497233a-989d-4890-b6f1-be1bffc187c7/deliverables/plot2_accuracy_vs_max_throughput.png)
- **Plot 3 — End-to-End Cost–Accuracy Pareto Plot (T7):** [plot3_t7_cost_accuracy_pareto.png](file:///C:/Users/chenw/.gemini/antigravity/brain/b497233a-989d-4890-b6f1-be1bffc187c7/deliverables/plot3_t7_cost_accuracy_pareto.png)

