import argparse
import base64
import concurrent.futures
import csv
import io
import json
import os
import time

import grpc
import pandas as pd
import soundfile as sf

from google.protobuf.struct_pb2 import Struct
from google.protobuf.json_format import ParseDict, MessageToDict

DEFAULT_ASR_ADDRESS = "localhost:50051"
DEFAULT_SENTIMENT_ADDRESS = "localhost:50052"
DEFAULT_POOL = "test_slice/test_slice.parquet"
DEFAULT_GOLD_COLUMN = "pseudo_gold_transcript"
DEFAULT_BATCH_SIZE = 1
DEFAULT_REPLICAS = 1
DEFAULT_CORES = 1
DEFAULT_DURATION = 120
DEFAULT_WORKERS = 64
DEFAULT_TIMEOUT = 300
DEFAULT_SLO_MS = 55111.72
DEFAULT_OUTPUT_DIR = "t7/results"

# DATA LOADING
def load_pool(path, mode, gold_column):
    df = pd.read_parquet(path)
    required = {"audio_id", "label"}
    if mode == "end-to-end":
        required.add("audio")
    elif mode == "gold-ablation":
        required.add(gold_column)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    records = []

    for _, row in df.iterrows():
        record = {
            "audio_id": str(row["audio_id"]),
            "label": str(row["label"]).strip()
        }
        if mode == "end-to-end":
            audio = row["audio"]
            audio_bytes = bytes(audio["bytes"])
            record["audio_base64"] = base64.b64encode(audio_bytes).decode("ascii")
            record["duration"] = float(sf.info(io.BytesIO(audio_bytes)).duration)
        else:
            transcript = row[gold_column]
            if pd.isna(transcript) or not str(transcript).strip():
                continue
            record["text"] = str(transcript).strip()
        records.append(record)

    if not records:
        raise ValueError("Empty valid records found")
    return records


# GRPC CLIENT
class GrpcClient:
    def __init__(self, address):
        self.channel = grpc.insecure_channel(address)
        self.predict = self.channel.unary_unary(
            "/model.Model/Predict",
            request_serializer=lambda x: x.SerializeToString(),
            response_deserializer=Struct.FromString
        )

    def call(self, payload, timeout):
        request = Struct()
        ParseDict(payload, request)
        response = self.predict(request, timeout=timeout)
        return MessageToDict(response)

    def close(self):
        self.channel.close()


# PERCENTILES
def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * p / 100
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return round(values[lower] * (1 - fraction) + values[upper] * fraction, 2)


def execute_end_to_end(sequence, record, scheduled_at, asr_client, sentiment_client, timeout):
    actual_start = time.monotonic()
    result = {
        "sequence": sequence,
        "audio_id": record["audio_id"],
        "expected": record["label"],
        "transcription": None,
        "prediction": None,
        "confidence": None,
        "correct": None,
        "error": None,
        "dispatch_lag_ms": (actual_start - scheduled_at) * 1000,
        "asr_latency_ms": None,
        "sentiment_latency_ms": None,
        "asr_queue_ms": None,
        "sentiment_queue_ms": None,
        "asr_inference_ms": None,
        "sentiment_inference_ms": None
    }

    try:
        asr_start = time.monotonic()
        asr_response = asr_client.call({"audio_base64": record["audio_base64"]}, timeout)
        result["asr_latency_ms"] = (time.monotonic() - asr_start) * 1000
        transcript = asr_response.get("transcription")
        if not transcript or not transcript.strip():
            raise ValueError("ASR returned an empty transcription")

        result["transcription"] = transcript
        result["asr_queue_ms"] = asr_response.get("_queue_ms")
        result["asr_inference_ms"] = asr_response.get("_inference_ms")


        sentiment_start = time.monotonic()
        sentiment_response = sentiment_client.call({"text": transcript}, timeout)
        result["sentiment_latency_ms"] = (time.monotonic() - sentiment_start) * 1000
        result["prediction"] = sentiment_response.get("sentiment")
        result["confidence"] = sentiment_response.get("confidence")
        result["sentiment_queue_ms"] = sentiment_response.get("_queue_ms")
        result["sentiment_inference_ms"] = sentiment_response.get("_inference_ms")
        prediction = result["prediction"]

        if prediction is not None:
            result["correct"] = str(prediction).strip().lower() == str(record["label"]).strip().lower()

    except Exception as error:
        result["error"] = str(error)

    result["end_to_end_latency_ms"] = (time.monotonic() - scheduled_at) * 1000

    return result

def execute_gold_ablation(sequence, record, scheduled_at, sentiment_client, timeout):

    actual_start = time.monotonic()

    result = {
        "sequence": sequence,
        "audio_id": record["audio_id"],
        "expected": record["label"],
        "transcription": record["text"],
        "prediction": None,
        "confidence": None,
        "correct": None,
        "error": None,
        "dispatch_lag_ms": (actual_start - scheduled_at) * 1000,
        "asr_latency_ms": None,
        "sentiment_latency_ms": None,
        "asr_queue_ms": None,
        "sentiment_queue_ms": None,
        "asr_inference_ms": None,
        "sentiment_inference_ms": None
    }

    try:
        sentiment_start = time.monotonic()
        response = sentiment_client.call({"text": record["text"]}, timeout)

        result["sentiment_latency_ms"] = (time.monotonic() - sentiment_start) * 1000
        result["prediction"] = response.get("sentiment")
        result["confidence"] = response.get("confidence")
        result["sentiment_queue_ms"] = response.get("_queue_ms")
        result["sentiment_inference_ms"] = response.get("_inference_ms")

        prediction = result["prediction"]
        if prediction is not None:
            result["correct"] = str(prediction).strip().lower() == str(record["label"]).strip().lower()

    except Exception as error:
        result["error"] = str(error)

    result["end_to_end_latency_ms"] = (time.monotonic() - scheduled_at) * 1000

    return result

# OPEN LOOP EXPERIMENT
def run_experiment(args, rate, records):
    sentiment_client = GrpcClient(args.sentiment_address)
    asr_client = None
    if args.mode == "end-to-end":
        asr_client = GrpcClient(args.asr_address)
    interval = 1.0 / rate
    start = time.monotonic()
    deadline = start + args.duration
    futures = []
    submitted = 0
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
    total_cores = args.replicas * (args.asr_cores + args.sentiment_cores if args.mode == "end-to-end" else args.sentiment_cores )

    print("MODE:", args.mode)
    print("ASR VARIANT:", args.asr_variant)
    print("SENTIMENT VARIANT:", args.sentiment_variant)
    print("BATCH SIZE:", args.batch_size)
    print("REPLICAS:", args.replicas)
    print("ASR CORES:", args.asr_cores if args.mode == "end-to-end" else 0)
    print("SENTIMENT CORES:", args.sentiment_cores)
    print("TOTAL CORES:", total_cores)
    print("COST:", total_cores)
    print(f"TARGET RATE: {rate} RPS")
    try:
        while True:
            scheduled_at = start + submitted * interval
            if scheduled_at >= deadline:
                break
            remaining = scheduled_at - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            record = records[submitted % len(records)]
            if args.mode == "end-to-end":
                future = executor.submit(execute_end_to_end, submitted, record, scheduled_at, asr_client, sentiment_client, args.timeout)
            else: 
                future = executor.submit(execute_gold_ablation, submitted, record, scheduled_at, sentiment_client, args.timeout)
            futures.append(future)
            submitted += 1
        print("Submitted:", submitted)
        results = []
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())

    finally:
        executor.shutdown(wait=True)
        sentiment_client.close()
        if asr_client is not None:
            asr_client.close()
        

    results.sort(key=lambda x: x["sequence"])
    successful = [r for r in results if r["error"] is None]
    failed = len(results) - len(successful)
    latencies = [r["end_to_end_latency_ms"] for r in results]
    asr_latencies = [r["asr_latency_ms"] for r in successful if r["asr_latency_ms"] is not None]
    sentiment_latencies = [r["sentiment_latency_ms"] for r in successful if r["sentiment_latency_ms"] is not None]
    queue_times = [sum(v for v in [r["asr_queue_ms"], r["sentiment_queue_ms"]] if v is not None) for r in successful if r["asr_queue_ms"] is not None or r["sentiment_queue_ms"] is not None ]
    inference_times = [sum(v for v in [r["asr_inference_ms"], r["sentiment_inference_ms"]] if v is not None) for r in successful if r["asr_inference_ms"] is not None or r["sentiment_inference_ms"] is not None]    
    accuracy_values = [r["correct"] for r in successful if r["correct"] is not None]
    accuracy = 100 * sum(accuracy_values) / len(accuracy_values) if accuracy_values else None
    p95 = percentile(latencies, 95)
    meets_slo = p95 is not None and p95 <= args.slo_ms and failed == 0
    summary = {
        "mode": args.mode,
        "asr_variant": args.asr_variant if args.mode == "end-to-end" else "whisper-large-v3 (pseudo-gold)",
        "sentiment_variant": args.sentiment_variant,
        "batch_size": args.batch_size,
        "replicas": args.replicas,
        "asr_cores": args.asr_cores if args.mode == "end-to-end" else 0,
        "sentiment_cores": args.sentiment_cores,
        "total_cores": total_cores, 
        "cost": args.replicas * (args.asr_cores + args.sentiment_cores if args.mode == "end-to-end" else args.sentiment_cores),
        "target_rps": rate,
        "submitted": submitted,
        "successful": len(successful),
        "failed": failed,
        "successful_throughput_rps": round(len(successful) / args.duration, 3),
        "p50_ms": percentile(latencies, 50),
        "p95_ms": p95,
        "p99_ms": percentile(latencies, 99),
        "asr_p50_ms": percentile(asr_latencies, 50),
        "asr_p95_ms": percentile(asr_latencies, 95),
        "asr_p99_ms": percentile(asr_latencies, 99),
        "sentiment_p50_ms": percentile(sentiment_latencies, 50),
        "sentiment_p95_ms": percentile(sentiment_latencies, 95),
        "sentiment_p99_ms": percentile(sentiment_latencies, 99),
        "queue_p50_ms": percentile(queue_times, 50),
        "queue_p95_ms": percentile(queue_times, 95),
        "inference_p50_ms": percentile(inference_times, 50),
        "inference_p95_ms": percentile(inference_times, 95),
        "accuracy_percent": round(accuracy, 2) if accuracy is not None else None,
        "meets_slo": meets_slo
    }

    os.makedirs(args.output_dir, exist_ok=True)
    asr_name = args.asr_variant or "whisper-large-v3"
    filename = (
        f"{args.mode}_{asr_name}_{args.sentiment_variant}_"
        f"b{args.batch_size}_"
        f"r{args.replicas}_"
        f"ac{args.asr_cores}_sc{args.sentiment_cores}_"
        f"rate{rate}.json"
    )

    with open(os.path.join(args.output_dir, filename), "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    # Save individual observations too.
    csv_path = os.path.join(args.output_dir, filename.replace(".json", ".csv"))
    if results: 
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    print("\nPROFILE RESULTS")
    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["end-to-end", "gold-ablation"], required=True)
    parser.add_argument("--asr-variant", default=None)
    parser.add_argument("--sentiment-variant", required=True)
    parser.add_argument("--asr-address", default=DEFAULT_ASR_ADDRESS)
    parser.add_argument("--sentiment-address", default=DEFAULT_SENTIMENT_ADDRESS)
    parser.add_argument("--pool", default=DEFAULT_POOL)
    parser.add_argument("--gold-column", default="pseudo_gold_transcript")
    parser.add_argument("--prepare-cache", action="store_true")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--replicas", type=int, default=DEFAULT_REPLICAS)
    parser.add_argument("--asr-cores", type=float, default=DEFAULT_CORES)
    parser.add_argument("--sentiment-cores", type=float, default=DEFAULT_CORES)
    parser.add_argument("--rates", default="0.1,0.2,0.4,0.6")
    parser.add_argument("--duration", type=int, default=DEFAULT_DURATION)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--slo-ms", type=float, default=DEFAULT_SLO_MS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if args.mode == "end-to-end" and not args.asr_variant:
        parser.error("--asr-variant is required for end-to-end")

    if args.batch_size not in (1, 4, 8):
        parser.error("Use batch sizes 1, 4, or 8")

        if args.replicas < 1:
            parser.error("Replicas and cores must be positive")
        
        if args.sentiment_cores <= 0:
            parser.error("Sentiment cores must be positive")

    if args.mode == "end-to-end" and args.asr_cores <= 0:
        parser.error("ASR cores must be positive")

    if args.duration <= 0 or args.workers <= 0:
        parser.error("Duration and workers must be positive")

    rates = sorted(set(float(x) for x in args.rates.split(",")))

    if not rates or any(rate <= 0 for rate in rates):
        parser.error("Rates must be positive")

    records = load_pool(args.pool, args.mode, args.gold_column)
    summaries = []

    for rate in rates:
        summary = run_experiment(args, rate, records)
        summaries.append(summary)

    passing = [s for s in summaries if s["meets_slo"]]
    maximum = max((s["target_rps"] for s in passing), default=None)

    print("\nT7 PROFILES SUMMARY")
    print("Mode:", args.mode)
    print("Maximum tested rate meeting SLO:", maximum)
    for s in summaries:
        print(
            f"{s['target_rps']} RPS | "
            f"p95={s['p95_ms']} ms | "
            f"throughput={s['successful_throughput_rps']} | "
            f"accuracy={s['accuracy_percent']} | "
            f"SLO={s['meets_slo']}"
        )


if __name__ == "__main__":
    main()
