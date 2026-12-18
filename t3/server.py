import os
import io
import time
import base64
import logging
import threading
import queue

from concurrent import futures

import boto3
import grpc
import numpy as np
import soundfile as sf
import torch
from pathlib import Path
from dotenv import load_dotenv

from scipy.signal import resample_poly
from prometheus_client import start_http_server, Counter, Histogram, Gauge

from google.protobuf.struct_pb2 import Struct
from google.protobuf.json_format import MessageToDict, ParseDict



# CONFIGURATIONS
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
SERVICE_TYPE = os.getenv("SERVICE_TYPE", "sentiment")
ASR_MODEL_VARIANT = os.getenv("ASR_MODEL_VARIANT", "whisper-tiny-onnx")
SENTIMENT_MODEL_VARIANT = os.getenv("SENTIMENT_MODEL_VARIANT", "cardiffnlp")
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "http://localhost:9000")
MINIO_USER = os.environ["MINIO_ROOT_USER"]
MINIO_PASSWORD = os.environ["MINIO_ROOT_PASSWORD"]
MODEL_BUCKET = os.getenv("MODEL_BUCKET", "model-registry")

GRPC_PORT = int(os.getenv("GRPC_PORT", "50051"))
METRICS_PORT = int(os.getenv("METRICS_PORT", "8000"))

BATCH_SIZE = int(os.getenv("BATCH_SIZE", "8"))
BATCH_TIMEOUT_MS = int(os.getenv("BATCH_TIMEOUT_MS", "100"))
MAX_QUEUE_SIZE = int(os.getenv("MAX_QUEUE_SIZE", "1000"))

if SERVICE_TYPE == "asr":
    MODEL_VARIANT = ASR_MODEL_VARIANT
elif SERVICE_TYPE == "sentiment":
    MODEL_VARIANT = SENTIMENT_MODEL_VARIANT 
    SENTIMENT_TAU = float(os.getenv("SENTIMENT_TAU", "0.99"))
else:
    raise ValueError(f"Unsupported SERVICE_TYPE: {SERVICE_TYPE}")
MODEL_PATH = f"/models/{MODEL_VARIANT}"
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# PROMETHEUS METRICS
REQUEST_COUNT = Counter("model_requests_total", "Total number of model requests")
REQUEST_LATENCY = Histogram("model_request_latency_seconds", "Request processing latency")
QUEUE_LENGTH = Gauge("model_queue_length", "Number of requests waiting in queue")
CURRENT_BATCH_SIZE = Gauge("model_current_batch_size", "Number of requests in current inference batch")
ASSERTIONS = Counter("model_assertions_total", "Model assertion results", ["result"])



def remap_sentiment(model_name, label, score=None, tau=None):
    label_lower = label.strip().lower()
    if model_name == "cardiffnlp":
        return label_lower.capitalize()

    elif model_name == "tabularisai":
        mapping = {
            "very negative": "Negative",
            "negative": "Negative",
            "neutral": "Neutral",
            "positive": "Positive",
            "very positive": "Positive"
        }
        if label_lower not in mapping:
            raise ValueError(f"Unknown TabularisAI label: {label}")
        return mapping[label_lower]
    
    elif model_name == "siebert" or model_name == "distilbert":
        if score is None or tau is None:
            raise ValueError("SieBERT and DistilBERT require score and tau")
        return "Neutral" if score < tau else label_lower.capitalize()
    
    else:
        raise ValueError(f"Unknown model: {model_name}")

    
# MINIO MODEL DOWNLOAD
def download_model():
    logger.info("Connecting to MinIO...")

    s3 = boto3.client(
        "s3",
        endpoint_url=MINIO_ENDPOINT,
        aws_access_key_id=MINIO_USER,
        aws_secret_access_key=MINIO_PASSWORD,
        region_name="us-east-1"
    )

    prefix = f"{MODEL_VARIANT}/"

    for attempt in range(30):
        try:
            response = s3.list_objects_v2(Bucket=MODEL_BUCKET, Prefix=prefix, MaxKeys=1)

            if response.get("Contents"):
                break

            raise RuntimeError(f"No model objects found: {prefix}")

        except Exception:
            if attempt == 29:
                raise

            logger.info("Waiting for MinIO...")
            time.sleep(2)

    os.makedirs(MODEL_PATH, exist_ok=True)
    paginator = s3.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=MODEL_BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            relative_path = key[len(prefix):]

            if not relative_path:
                continue

            local_file = os.path.join(MODEL_PATH, relative_path)
            os.makedirs(os.path.dirname(local_file), exist_ok=True)

            if not os.path.exists(local_file):
                logger.info("Downloading %s", key)
                s3.download_file(MODEL_BUCKET, key, local_file)

    logger.info("Model downloaded: %s", MODEL_VARIANT)



def load_model():
    if SERVICE_TYPE == "asr":
        from transformers import Speech2TextTokenizer, Speech2TextFeatureExtractor, AutoTokenizer, pipeline
        logger.info("Loading %s model: %s", SERVICE_TYPE, ASR_MODEL_VARIANT)
        if MODEL_VARIANT == "s2t-small-librispeech":
            tokenizer = Speech2TextTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
            feature_extractor = Speech2TextFeatureExtractor.from_pretrained(MODEL_PATH, local_files_only=True)
            return pipeline("automatic-speech-recognition", model=MODEL_PATH, tokenizer=tokenizer, feature_extractor=feature_extractor, device=-1)
        elif MODEL_VARIANT == "whisper-tiny-onnx":
            from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
            model = ORTModelForSpeechSeq2Seq.from_pretrained(MODEL_PATH, provider="CPUExecutionProvider", local_files_only=True)
            return pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer, feature_extractor=processor.feature_extractor, device=-1)
        else: 
            return pipeline("automatic-speech-recognition", model=MODEL_PATH, device=-1)

    elif SERVICE_TYPE == "sentiment":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        logger.info("Loading %s model: %s", SERVICE_TYPE, SENTIMENT_MODEL_VARIANT)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH, local_files_only=True)
        model.eval()
        return {"model": model, "tokenizer": tokenizer}

    else:
        raise ValueError(f"Unsupported SERVICE_TYPE: {SERVICE_TYPE}")


def decode_audio(audio_base64):
    audio_bytes = base64.b64decode(audio_base64)
    audio, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if sample_rate != 16000:
        audio = resample_poly(audio, 16000, sample_rate).astype(np.float32)
        sample_rate = 16000

    return {"raw": audio, "sampling_rate": sample_rate}


def run_inference(model, requests):
    if SERVICE_TYPE == "asr":
        audio_inputs = [decode_audio(req["audio_base64"]) for req in requests]
        durations = [len(audio["raw"]) / audio["sampling_rate"] for audio in audio_inputs]
        pipeline_inputs = [{ 
            "raw": audio["raw"].copy(), 
            "sampling_rate": audio["sampling_rate"] } 
            for audio in audio_inputs
        ]
        results = model(pipeline_inputs, batch_size=len(pipeline_inputs))
        
        return [
            {
                "transcription": result["text"],
                "clip_duration_seconds": durations[i]
            } for i, result in enumerate(results)
        ]

    elif SERVICE_TYPE == "sentiment":
        texts = [request["text"] for request in requests]
        tokenizer = model["tokenizer"]
        classifier = model["model"]
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")

        with torch.inference_mode():
            outputs = classifier(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=-1)

    results = []
    id2label = classifier.config.id2label
    labels = [str(id2label.get(i, id2label.get(str(i), f"LABEL_{i}")))
        for i in range(len(probabilities[0]))]

    if any(label.upper().startswith("LABEL_") for label in labels):
        raise ValueError(f"Model {MODEL_VARIANT} has generic labels.\nConfigure its actual id2label mapping before inference.")


    labels = [label.lower() for label in labels]

    for probs in probabilities:
        index = int(torch.argmax(probs))
        original_label = labels[index]
        confidence = float(probs[index])
        prediction = remap_sentiment( model_name=MODEL_VARIANT, label=original_label, score=confidence, tau=SENTIMENT_TAU )
        results.append({
            "sentiment": prediction,
            "confidence": float(probs[index]),
            "scores": {
                labels[i]: float(probs[i])
                for i in range(len(probs))
            }
        })

    return results


# BATCH QUEUE
class BatchProcessor:
    def __init__(self, model):
        self.model = model
        self.requests = queue.Queue(maxsize=MAX_QUEUE_SIZE)
        self.timeout = BATCH_TIMEOUT_MS / 1000
        self.worker = threading.Thread(target=self.process_batches, daemon=True)
        self.worker.start()

    def submit(self, request):
        future = futures.Future()
        enqueued_at = time.monotonic()
        self.requests.put((request, future, enqueued_at), timeout=30)
        QUEUE_LENGTH.set(self.requests.qsize())
        return future.result(timeout=300)

    def process_batches(self):
        while True:
            try:
                first = self.requests.get(timeout=1)
            except queue.Empty:
                continue

            batch = [first]
            deadline = time.monotonic() + self.timeout

            while len(batch) < BATCH_SIZE:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break

                try:
                    item = self.requests.get(timeout=remaining)
                    batch.append(item)

                except queue.Empty:
                    break

            QUEUE_LENGTH.set(self.requests.qsize())
            CURRENT_BATCH_SIZE.set(len(batch))
            now = time.monotonic()
            requests = [item[0] for item in batch]
            queue_times = [(now - item[2]) * 1000 for item in batch]
            try:
                inference_start = time.monotonic()
                results = run_inference(self.model, requests)
                inference_ms = (time.monotonic() - inference_start) * 1000
                assert len(results) == len(batch), ("Batch output count does not match input count")

                for result, item, queue_ms in zip(results, batch, queue_times):
                    request, future, enqueued_at = item
                    result["_queue_ms"] = queue_ms
                    result["_inference_ms"] = inference_ms
                    result["_server_ms"] = (time.monotonic() - enqueued_at) * 1000
                    if SERVICE_TYPE == "asr":
                        assert isinstance(result.get("transcription"), str)
                    else:
                        assert result.get("sentiment") is not None
                    future.set_result(result)
                ASSERTIONS.labels(result="pass").inc(len(batch))
            
            except Exception as error:
                logger.exception("Batch inference failed")
                ASSERTIONS.labels(result="fail").inc(len(batch))

                for _, future, _ in batch:
                    if not future.done():
                        future.set_exception(error)

            finally:
                CURRENT_BATCH_SIZE.set(0)

                for _ in batch:
                    self.requests.task_done()


# GRPC SERVICE
class ModelService:

    def __init__(self, batcher):
        self.batcher = batcher

    def Predict(self, request, context):
        REQUEST_COUNT.inc()
        start = time.perf_counter()
        try:
            data = MessageToDict( request, preserving_proto_field_name=True )

            if SERVICE_TYPE == "asr":
                if not data.get("audio_base64"):
                    context.abort( grpc.StatusCode.INVALID_ARGUMENT, "audio_base64 is required" )

            else:
                if not data.get("text", "").strip():
                    context.abort( grpc.StatusCode.INVALID_ARGUMENT, "text is required" )

            result = self.batcher.submit(data)
            return ParseDict(result, Struct())

        except Exception as error:
            if context.code() is not None:
                raise
            context.abort(grpc.StatusCode.INTERNAL, str(error))
        finally:
            REQUEST_LATENCY.observe( time.perf_counter() - start )


# START SERVER
def main():
    logger.info("Starting %s service", SERVICE_TYPE)
    
    download_model() # Download selected model from MinIO
    model = load_model() # Load model    
    start_http_server(METRICS_PORT) # Start Prometheus endpoint
    logger.info( "Prometheus metrics listening on port %s", METRICS_PORT )
    
    # Initialize batching
    batcher = BatchProcessor(model)
    service = ModelService(batcher)

    # Create gRPC server
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=16))
    handler = grpc.method_handlers_generic_handler(
        "model.Model",
        {
            "Predict": grpc.unary_unary_rpc_method_handler(
                service.Predict,
                request_deserializer=Struct.FromString,
                response_serializer=lambda response:
                    response.SerializeToString()
            )
        }
    )

    server.add_generic_rpc_handlers((handler,))
    server.add_insecure_port(f"0.0.0.0:{GRPC_PORT}")
    server.start()
    logger.info("%s service ready on port %s", SERVICE_TYPE, GRPC_PORT )
    server.wait_for_termination()


if __name__ == "__main__":
    main()
