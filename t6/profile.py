import argparse
import base64
import concurrent.futures
import csv
import io
import json
import os
import random
import statistics
import time

import grpc
import pandas as pd
import soundfile as sf

from google.protobuf.struct_pb2 import Struct
from google.protobuf.json_format import ParseDict, MessageToDict

DEFAULT_ADDRESS = "localhost:50051"
DEFAULT_POOL = "load_pool/load_pool_ordered.parquet"
DEFAULT_CACHE = "t6/asr_cache.json"
DEFAULT_BATCH_SIZE = 1
DEFAULT_REPLICAS = 1
DEFAULT_CORES = 1
DEFAULT_DURATION = 120
DEFAULT_WORKERS = 64
DEFAULT_TIMEOUT = 300
DEFAULT_SLO_MS = 55111.72
DEFAULT_OUTPUT_DIR = "t6/results"

# DATA LOADING
def load_pool(path):
    df = pd.read_parquet(path)
    required = {"audio", "audio_id", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    records = []

    for _, row in df.iterrows():
        audio = row["audio"]
        audio_bytes = bytes(audio["bytes"])
        duration = sf.info(io.BytesIO(audio_bytes)).duration

        records.append({
            "audio_id": str(row["audio_id"]),
            "audio_base64": base64.b64encode(audio_bytes).decode("ascii"),
            "label": str(row["label"]).strip(),
            "duration": float(duration)
        })

    if not records:
        raise ValueError("Empty load pool")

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


# ASR CACHE GENERATION
def prepare_asr_cache(args):
    records = load_pool(args.pool)
    client = GrpcClient(args.address)
    os.makedirs(os.path.dirname(args.cache) or ".", exist_ok=True)
    cached = []
    try:
        for i, record in enumerate(records):
            try:
                result = client.call({"audio_base64": record["audio_base64"]}, args.timeout)
                cached.append({
                    "audio_id": record["audio_id"],
                    "text": result["transcription"],
                    "label": record["label"]
                })

            except Exception as error:
                print(f"Cache error {record['audio_id']}: {error}")

            if (i + 1) % 50 == 0:
                print(f"Cached {i + 1}/{len(records)}")

    finally:
        client.close()

    with open(args.cache, "w", encoding="utf-8") as f:
        json.dump(cached, f, indent=2)

    print(f"\nASR cache saved: {args.cache}")
    print(f"Successful transcripts: {len(cached)}")


def load_sentiment_cache(path):
    with open(path, encoding="utf-8") as f:
        records = json.load(f)

    if not records:
        raise ValueError("Sentiment cache is empty")

    return records

# REQUEST CREATION
def make_payload(stage, record):
    if stage == "asr":
        return {"audio_base64": record["audio_base64"]}
    return {"text": record["text"]}

# SINGLE REQUEST
def execute_request(sequence, record, scheduled_at, client, stage, timeout):
    actual_start = time.monotonic()
    result = {
        "sequence": sequence,
        "audio_id": record["audio_id"],
        "expected": record["label"],
        "prediction": None,
        "confidence": None,
        "correct": None,
        "error": None,
        "dispatch_lag_ms": (actual_start - scheduled_at) * 1000
    }

    try:
        response = client.call(make_payload(stage, record), timeout)
        result["prediction"] = response.get("transcription") if stage == "asr" else response.get("sentiment")
        result["confidence"] = response.get("confidence")

        # Accuracy is meaningful for sentiment here.
        # The pool label is not an ASR reference transcript.
        if stage == "sentiment":
            result["correct"] = result["prediction"].strip().lower() == record["label"].strip().lower()

        # Timing instrumentation supplied by server.py
        result["queue_ms"] = response.get("_queue_ms")
        result["batch_inference_ms"] = response.get("_inference_ms")
        result["server_ms"] = response.get("_server_ms")
        result["grpc_latency_ms"] = (time.monotonic() - actual_start) * 1000

        if result["server_ms"] is not None:
            result["network_serialization_ms"] = max(0, result["grpc_latency_ms"] - result["server_ms"])
        else:
            result["network_serialization_ms"] = None

    except Exception as error:
        result["error"] = str(error)
        result["grpc_latency_ms"] = (time.monotonic() - actual_start) * 1000
        result["queue_ms"] = None
        result["batch_inference_ms"] = None
        result["server_ms"] = None
        result["network_serialization_ms"] = None

    result["end_to_end_latency_ms"] = (time.monotonic() - scheduled_at) * 1000
    return result


# OPEN LOOP EXPERIMENT
def run_experiment(args, rate):
    if args.stage == "asr":
        records = load_pool(args.pool)
    else:
        records = load_sentiment_cache(args.cache)

    client = GrpcClient(args.address)
    interval = 1.0 / rate
    start = time.monotonic()
    deadline = start + args.duration
    futures = []
    submitted = 0
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)

    print(f"STAGE: {args.stage}")
    print(f"VARIANT: {args.variant}")
    print(f"BATCH SIZE: {args.batch_size}")
    print(f"REPLICAS: {args.replicas}")
    print(f"CORES PER REPLICA: {args.cores}")
    print(f"COST: {args.replicas * args.cores}")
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
            future = executor.submit(execute_request, submitted, record, scheduled_at, client, args.stage, args.timeout)
            futures.append(future)
            submitted += 1
        print(f"Submitted: {submitted}")
        results = []
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())

    finally:
        executor.shutdown(wait=True)
        client.close()

    results.sort(key=lambda x: x["sequence"])
    successful = [r for r in results if r["error"] is None]
    failed = len(results) - len(successful)
    latencies = [r["end_to_end_latency_ms"] for r in results]
    successful_latencies = [r["end_to_end_latency_ms"] for r in successful]
    queue_times = [r["queue_ms"] for r in successful if r["queue_ms"] is not None]
    inference_times = [r["batch_inference_ms"] for r in successful if r["batch_inference_ms"] is not None]
    network_times = [r["network_serialization_ms"] for r in successful if r["network_serialization_ms"] is not None]
    accuracy_values = [r["correct"] for r in successful if r["correct"] is not None]
    accuracy = 100 * sum(accuracy_values) / len(accuracy_values) if accuracy_values else None
    p95 = percentile(latencies, 95)
    meets_slo = p95 is not None and p95 <= args.slo_ms and failed == 0
    summary = {
        "stage": args.stage,
        "variant": args.variant,
        "batch_size": args.batch_size,
        "replicas": args.replicas,
        "cores_per_replica": args.cores,
        "cost": args.replicas * args.cores,
        "target_rps": rate,
        "submitted": submitted,
        "successful": len(successful),
        "failed": failed,
        "successful_throughput_rps": round(len(successful) / args.duration, 3),
        "p50_ms": percentile(latencies, 50),
        "p95_ms": p95,
        "p99_ms": percentile(latencies, 99),
        "queue_p50_ms": percentile(queue_times, 50),
        "queue_p95_ms": percentile(queue_times, 95),
        "inference_p50_ms": percentile(inference_times, 50),
        "inference_p95_ms": percentile(inference_times, 95),
        "network_serialization_p50_ms": percentile(network_times, 50),
        "network_serialization_p95_ms": percentile(network_times, 95),
        "accuracy_percent": round(accuracy, 2) if accuracy is not None else None,
        "meets_slo": meets_slo
    }

    os.makedirs(args.output_dir, exist_ok=True)

    filename = (
        f"{args.stage}_{args.variant}_"
        f"b{args.batch_size}_"
        f"r{args.replicas}_"
        f"c{args.cores}_"
        f"rate{rate}.json"
    )

    with open(os.path.join(args.output_dir, filename), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save individual observations too.
    csv_path = os.path.join(args.output_dir, filename.replace(".json", ".csv"))
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\nEXPERIMENT RESULTS")
    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["asr", "sentiment"], required=True)
    parser.add_argument("--address", default=DEFAULT_ADDRESS)
    parser.add_argument("--pool", default=DEFAULT_POOL)
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument("--prepare-cache", action="store_true")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--replicas", type=int, default=DEFAULT_REPLICAS)
    parser.add_argument("--cores", type=float, default=DEFAULT_CORES)
    parser.add_argument("--rates", default="0.1,0.2,0.4,0.6")
    parser.add_argument("--duration", type=int, default=DEFAULT_DURATION)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--slo-ms", type=float, default=DEFAULT_SLO_MS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if args.prepare_cache:
        if args.stage != "asr":
            parser.error("--prepare-cache requires --stage asr")

        prepare_asr_cache(args)
        return

    if args.batch_size not in (1, 4, 8):
        parser.error("Use batch sizes 1, 4, or 8")

    if args.replicas < 1 or args.cores <= 0:
        parser.error("Replicas and cores must be positive")

    rates = sorted(set(float(x) for x in args.rates.split(",")))
    if not rates or any(rate <= 0 for rate in rates):
        parser.error("Rates must be positive")
    if args.stage == "sentiment" and not os.path.exists(args.cache):
        parser.error("Sentiment cache not found. Prepare it first.")

    summaries = []
    for rate in rates:
        summary = run_experiment(args, rate)
        summaries.append(summary)

    passing = [s for s in summaries if s["meets_slo"]]
    maximum = max((s["target_rps"] for s in passing), default=None)

    print("T6 EXPERIMENT SUMMARY")
    print(f"Stage: {args.stage}")
    print(f"Variant: {args.variant}")
    print(f"Maximum tested rate meeting SLO: {maximum}")
    print("\nAll rates:")
    for s in summaries:
        print(
            f"{s['target_rps']} RPS | "
            f"p95={s['p95_ms']} ms | "
            f"throughput={s['successful_throughput_rps']} | "
            f"meets SLO={s['meets_slo']}"
        )


if __name__ == "__main__":
    main()
