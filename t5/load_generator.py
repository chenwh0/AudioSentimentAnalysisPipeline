import io
import soundfile
import argparse
import base64
import concurrent.futures
import csv
import json
import os
import time

import grpc
import pandas as pd
from google.protobuf.struct_pb2 import Struct
from google.protobuf.json_format import ParseDict, MessageToDict

import subprocess


def get_model_info(container):
    try:
        env = subprocess.check_output(
            [
                "docker", "inspect", container,
                "--format", "{{range .Config.Env}}{{println .}}{{end}}"
            ],
            text=True
        )

        config = dict(
            line.split("=", 1)
            for line in env.splitlines()
            if "=" in line
        )

        if config.get("SERVICE_TYPE") == "asr":
            variant = config.get("ASR_MODEL_VARIANT")
        else:
            variant = config.get("SENTIMENT_MODEL_VARIANT")

        return {
            "container": container,
            "service_type": config.get("SERVICE_TYPE"),
            "model_variant": variant,
            "model_path": f"/models/{variant}",
            "sentiment_tau": config.get("SENTIMENT_TAU")
        }

    except Exception as e:
        return {"container": container, "error": str(e)}
    
def load_pool(path):
    df = pd.read_parquet(path)

    required = {"audio", "audio_id", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    records = []
    for _, row in df.iterrows():
        audio = row["audio"]
        if not isinstance(audio, dict) or "bytes" not in audio:
            raise ValueError(f"Invalid audio field: {row['audio_id']}")

        audio_bytes = audio["bytes"]
        if not audio_bytes:
            raise ValueError(f"Empty audio: {row['audio_id']}")
        duration = soundfile.info(io.BytesIO(bytes(audio_bytes))).duration
        records.append({
            "audio_id": str(row["audio_id"]),
            "audio_base64": base64.b64encode(bytes(audio_bytes)).decode("ascii"),
            "label": str(row["label"]).strip(),
            "clip_duration_seconds": float(duration)
        })

    if not records:
        raise ValueError("Load pool is empty")

    return records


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


def run_pipeline(record, asr, sentiment, timeout):
    # Stage 1: ASR using original audio
    asr_start = time.monotonic()
    asr_result = asr.call({"audio_base64": record["audio_base64"]}, timeout)
    asr_latency_ms = (time.monotonic() - asr_start) * 1000

    transcript = asr_result["transcription"]
    if not transcript.strip():
        raise ValueError("ASR returned an empty transcript")
    
    # Stage 2: Sentiment using actual ASR output
    sentiment_start = time.monotonic()
    sentiment_result = sentiment.call({"text": transcript}, timeout)
    sentiment_latency_ms = (time.monotonic() - sentiment_start) * 1000
    prediction = sentiment_result["sentiment"]
    expected = record["label"]

    return {
        "audio_id": record["audio_id"],
        "transcript": transcript,
        "expected": expected,
        "prediction": prediction,
        "confidence": sentiment_result.get("confidence"),
        "correct": prediction.strip().lower() == expected.lower(),
        "asr_latency_ms": asr_latency_ms,
        "sentiment_latency_ms": sentiment_latency_ms
    }


def execute_request(sequence, record, scheduled_at, asr, sentiment, timeout):
    actual_start = time.monotonic()

    result = {
        "sequence": sequence,
        "audio_id": record["audio_id"],
        "expected": record["label"],
        "clip_duration_seconds": record["clip_duration_seconds"],
        "real_time_factor": None,
        "prediction": None,
        "transcript": None,
        "confidence": None,
        "correct": False,
        "error": None,
        "dispatch_lag_ms": (actual_start - scheduled_at) * 1000
    }

    try:
        pipeline_result = run_pipeline(record, asr, sentiment, timeout)
        result.update(pipeline_result)

    except Exception as e:
        result["error"] = str(e)

    finally:
        completed_at = time.monotonic()
        result["pipeline_latency_ms"] = (completed_at - actual_start) * 1000
        result["end_to_end_latency_ms"] = (completed_at - scheduled_at) * 1000
        result["real_time_factor"] = (result["end_to_end_latency_ms"] / 1000) / record["clip_duration_seconds"]
    return result


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * p / 100
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return round(values[lower] * (1 - fraction) + values[upper] * fraction, 2)


def run_test(args):
    records = load_pool(args.pool)
    asr_model = get_model_info("asr-server")
    sentiment_model = get_model_info("sentiment-server")

    print("ASR MODEL:")
    print(json.dumps(asr_model, indent=2))

    print("\nSENTIMENT MODEL:")
    print(json.dumps(sentiment_model, indent=2))

    print(f"Loaded {len(records)} ordered examples from {args.pool}")

    asr = GrpcClient(args.asr_address)
    sentiment = GrpcClient(args.sentiment_address)

    interval = 1.0 / args.rate
    start = time.monotonic()
    deadline = start + args.duration

    pending = []
    submitted = 0
    results = []

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)

    print(f"Starting open-loop test: {args.rate} RPS for {args.duration} seconds")

    try:
        while True:
            scheduled_at = start + submitted * interval
            if scheduled_at >= deadline:
                break

            remaining = scheduled_at - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)

            # Preserve dataset order; cycle only if the test exceeds pool length
            record = records[submitted % len(records)]

            future = executor.submit(
                execute_request,
                submitted,
                record,
                scheduled_at,
                asr,
                sentiment,
                args.timeout
            )

            pending.append(future)
            submitted += 1

        print(f"Submitted {submitted} requests. Waiting for completion...")

        for future in concurrent.futures.as_completed(pending):
            results.append(future.result())

    finally:
        executor.shutdown(wait=True)
        asr.close()
        sentiment.close()

    results.sort(key=lambda r: r["sequence"])

    os.makedirs(args.output_dir, exist_ok=True)

    # Save individual request results
    results_path = os.path.join(args.output_dir, "results.csv")
    with open(results_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    successful = [r for r in results if r["error"] is None]
    failed = len(results) - len(successful)
    correct = sum(r["correct"] for r in successful)

    accuracy = 100 * correct / len(successful) if successful else 0
    error_rate = 100 * failed / submitted if submitted else 0

    end_to_end = [r["end_to_end_latency_ms"] for r in results]
    pipeline_latency = [r["pipeline_latency_ms"] for r in results]
    dispatch_lag = [r["dispatch_lag_ms"] for r in results]
    rtf_values = [r["real_time_factor"] for r in successful]
    asr_latencies = [r["asr_latency_ms"] for r in successful]
    sentiment_latencies = [r["sentiment_latency_ms"] for r in successful]

    summary = {
        "target_rps": args.rate,
        "duration_seconds": args.duration,
        "submitted": submitted,
        "completed": len(results),
        "successful": len(successful),
        "failed": failed,
        "accuracy_percent": round(accuracy, 2),
        "error_rate_percent": round(error_rate, 2),
        "successful_throughput_rps": round(len(successful) / args.duration, 2),
        "end_to_end_latency_p50_ms": percentile(end_to_end, 50),
        "end_to_end_latency_p95_ms": percentile(end_to_end, 95),
        "end_to_end_latency_p99_ms": percentile(end_to_end, 99),
        "asr_latency_p50_ms": percentile(asr_latencies, 50),
        "asr_latency_p95_ms": percentile(asr_latencies, 95),
        "sentiment_latency_p50_ms": percentile(sentiment_latencies, 50),
        "sentiment_latency_p95_ms": percentile(sentiment_latencies, 95),
        "pipeline_latency_p95_ms": percentile(pipeline_latency, 95),
        "dispatch_lag_p95_ms": percentile(dispatch_lag, 95),
        "mean_real_time_factor": round(sum(rtf_values) / len(rtf_values), 3) if rtf_values else None,
        "p95_real_time_factor": percentile(rtf_values, 95)
    }
    metadata = {
        "asr_model": asr_model,
        "sentiment_model": sentiment_model,
        "pool": args.pool,
        "seed": 8001,
        "ordering": "deterministic parquet row order",
        "target_rps": args.rate,
        "duration_seconds": args.duration,
        "workers": args.workers,
        "timeout_seconds": args.timeout
    }
    summary_path = os.path.join(args.output_dir, "summary.json")
    metadata_path = os.path.join(args.output_dir, "metadata.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nLOAD TEST RESULTS")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nResults:", results_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--pool", default="load_pool/load_pool_ordered.parquet")
    parser.add_argument("--rate", type=float, default=5)
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=300)

    parser.add_argument("--asr-address", default="localhost:50051")
    parser.add_argument("--sentiment-address", default="localhost:50052")
    parser.add_argument("--output-dir", default="t5/results")

    args = parser.parse_args()

    if args.rate <= 0 or args.duration <= 0 or args.workers <= 0:
        parser.error("Rate, duration, and workers must be positive")

    run_test(args)
