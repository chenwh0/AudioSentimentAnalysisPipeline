import time
import base64
import argparse
import threading
import concurrent.futures
from pathlib import Path

import grpc
import pandas as pd
import numpy as np

from google.protobuf.struct_pb2 import Struct
from google.protobuf.json_format import ParseDict, MessageToDict
from prometheus_client import start_http_server


ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "load_pool" / "load_pool_ordered.parquet"
OUTPUT = Path(__file__).resolve().parent / "outputs"
OUTPUT.mkdir(exist_ok=True)


def make_client(port):
    channel = grpc.insecure_channel(f"localhost:{port}")

    predict = channel.unary_unary(
        "/model.Model/Predict",
        request_serializer=lambda request: request.SerializeToString(),
        response_deserializer=Struct.FromString
    )

    return channel, predict


def run_request(index, row, port):
    start = time.perf_counter()

    channel, predict = make_client(port)

    try:
        audio = row["audio"]["bytes"]

        payload = { "audio_base64": base64.b64encode(audio).decode("utf-8")}

        request = ParseDict(payload, Struct())
        response = predict(request, timeout=300)
        latency = time.perf_counter() - start
        result = MessageToDict(response)
        return {
            "index": index,
            "audio_id": row["audio_id"],
            "success": True,
            "latency_seconds": latency,
            "transcription": result.get("transcription", ""),
            "error": ""
        }

    except Exception as error:
        return {
            "index": index,
            "audio_id": row["audio_id"],
            "success": False,
            "latency_seconds": time.perf_counter() - start,
            "transcription": "",
            "error": str(error)
        }

    finally:
        channel.close()


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--port", type=int, default=50051)
    args = parser.parse_args()

    print("Loading actual evaluation dataset...")

    df = pd.read_parquet(DATASET)

    print("Dataset size:", len(df))

    sample = df.head(min(args.requests, len(df)))

    print("Requests:", len(sample))
    print("Workers:", args.workers)
    print("gRPC port:", args.port)

    results = []

    start = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:

        futures_list = [
            executor.submit(run_request, index, row, args.port)
            for index, row in sample.iterrows()
        ]

        for future in concurrent.futures.as_completed(futures_list):
            result = future.result()
            results.append(result)

            if len(results) % 10 == 0:
                print(f"Completed {len(results)}/{len(sample)}")

    elapsed = time.perf_counter() - start

    results_df = pd.DataFrame(results)

    timestamp = time.strftime("%Y%m%d_%H%M%S")

    output_file = OUTPUT / f"load_test_{timestamp}.csv"

    results_df.to_csv(output_file, index=False)

    successful = results_df[results_df["success"]]

    print("\n========== LOAD TEST RESULTS ==========")

    print("Total requests:", len(results_df))
    print("Successful:", len(successful))
    print("Failed:", len(results_df) - len(successful))
    print("Total time:", round(elapsed, 2), "seconds")
    print("Throughput:", round(len(results_df) / elapsed, 2), "requests/sec")

    if len(successful):
        latencies = successful["latency_seconds"]
        print("Mean latency:", round(latencies.mean(), 3))
        print("P50 latency:", round(latencies.quantile(.50), 3))
        print("P95 latency:", round(latencies.quantile(.95), 3))
        print("P99 latency:", round(latencies.quantile(.99), 3))

    print("\nResults saved:", output_file)


if __name__ == "__main__":
    main()
