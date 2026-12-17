"""Генератор нагрузки: батчи из эталонного parquet (S3) -> FastAPI /predict."""

from __future__ import annotations

import io
import logging
import os
import random
import signal
import sys
import threading
import types

import pandas as pd
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("traffic-generator")

# Вариант А: поведение зафиксировано в коде, тюнинг через env не нужен.
MEAN_INTERVAL_SEC = 180.0
BATCH_MIN, BATCH_MAX = 1, 100

stop_event = threading.Event()


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"env {name}: missing or empty")
    return value


def handle_signal(signum: int, _frame: types.FrameType | None) -> None:
    log.info("Signal %s received, graceful shutdown", signum)
    stop_event.set()


def load_reference(path: str, endpoint: str, key: str, secret: str) -> pd.DataFrame:
    storage_options = {
        "key": key,
        "secret": secret,
        # MinIO ждёт регион; без него botocore может упасть NoRegionError
        "client_kwargs": {"endpoint_url": endpoint, "region_name": "us-east-1"},
    }
    df = pd.read_parquet(path, storage_options=storage_options)
    if df.empty:
        raise RuntimeError(f"Reference dataset is empty: {path}")
    return df


def main() -> int:
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    predict_url = require_env("PREDICT_URL")
    s3_endpoint = require_env("S3_ENDPOINT_URL")
    reference_path = require_env("REFERENCE_S3_PATH")
    access_key = require_env("AWS_ACCESS_KEY_ID")
    secret_key = require_env("AWS_SECRET_ACCESS_KEY")

    ref = load_reference(reference_path, s3_endpoint, access_key, secret_key)
    log.info(
        "Reference rows=%d mean_interval=%.0fs target=%s",
        len(ref),
        MEAN_INTERVAL_SEC,
        predict_url,
    )

    rng = random.Random()
    with requests.Session() as session:
        while not stop_event.is_set():
            sample_size = min(rng.randint(BATCH_MIN, BATCH_MAX), len(ref))
            buffer = io.BytesIO()
            ref.sample(n=sample_size).to_parquet(buffer, index=False)
            buffer.seek(0)
            files = {
                "file": ("batch.parquet", buffer, "application/vnd.apache.parquet")
            }
            try:
                # (connect, read): худший случай ~15 с < grace 30 с
                resp = session.post(predict_url, files=files, timeout=(5, 10))
                status = str(resp.status_code)
            except requests.RequestException as exc:
                status = f"ERR: {exc}"
            delay = rng.expovariate(1.0 / MEAN_INTERVAL_SEC)
            log.info("Batch=%d status=%s next=%.2fs", sample_size, status, delay)
            stop_event.wait(delay)

    log.info("Shutdown complete")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        log.exception("Fatal error")
        sys.exit(1)
