"""
reference = Parquet из MinIO (эталон), current = сгенерированные данные из Postgres.
Метрики как в скрипте 2: KS (p < 0.01) для числовых, PSI (> 0.35) для категориальных.
Dataset drift: доля дрейфующих колонок >= DRIFT_SHARE (один порог везде).
Запуск: python drift_detector.py  (в KubernetesPodOperator: do_xcom_push=True)
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pandas as pd
from botocore.config import Config
from evidently import Report
from evidently.presets import DataDriftPreset
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool


def get_required_env(name: str) -> str:
    val = os.getenv(name)
    if not val:
        raise RuntimeError(f"Отсутствует обязательная переменная окружения: {name}")
    return val


# ---------------- КОНФИГУРАЦИЯ ----------------
INTERNAL = get_required_env("MINIO_INTERNAL_URL")
PUBLIC = get_required_env("MINIO_PUBLIC_URL")
BUCKET = get_required_env("MINIO_BUCKET")
DRIFT_SHARE = float(os.getenv("DRIFT_SHARE", "0.2"))

ACCESS_KEY = get_required_env("AWS_ACCESS_KEY_ID")
ACCESS_SEC = get_required_env("AWS_SECRET_ACCESS_KEY")

# Превращаем postgresql://... из Airflow Connection в postgresql+psycopg2://... для SQLAlchemy
raw_pg_uri = get_required_env("AIRFLOW_CONN_POSTGRES_MAIN")
db_url = raw_pg_uri.replace("postgresql://", "postgresql+psycopg://", 1).replace(
    "postgres://", "postgresql+psycopg://", 1
)

# ---------------- 1. загрузка двух датасетов ----------------
# ---------------- 1.1 загрузка из s3 MinIO ----------------
storage_options = {
    "key": ACCESS_KEY,
    "secret": ACCESS_SEC,
    "client_kwargs": {"endpoint_url": INTERNAL},
}
s3_path = "s3://reference-data-for-simulation/reference-dataframe-for-simulation-(1000,21).parquet"
ref = pd.read_parquet(s3_path, storage_options=storage_options)
# ---------------- 1.2 загрузка из PostgreSQL ----------------
# NullPool: соединение закрывается физически сразу после выхода из with
engine = create_engine(db_url, poolclass=NullPool, connect_args={"connect_timeout": 10})
try:
    with engine.connect() as conn:
        cur = pd.read_sql_query('SELECT * FROM "trip_statistics"', conn)
finally:
    engine.dispose()

# ---------------- 1.* Проверка колонок и типов ----------------
if cur.empty:
    raise ValueError("Current dataset is empty")
missing_in_cur = set(ref.columns) ^ set(cur.columns)
if missing_in_cur:
    raise ValueError(
        f"В current_data отсутствуют обязательные колонки: {missing_in_cur}"
    )
# Выравниваем порядок колонок
cur = cur[ref.columns]
dtype_mapping = {
    **{col: "int64" for col in ref.select_dtypes("uint8").columns},
    **{col: "float64" for col in ref.select_dtypes("float32").columns},
    "trip_duration": "float64",
    "minute_of_day": "float64",
}
ref = ref.astype(dtype_mapping)
diff_dtypes = ref.dtypes.compare(cur.dtypes)
if not diff_dtypes.empty:
    raise TypeError(f"Остались несовпадающие типы данных:\n{diff_dtypes}")

# ---------------- 2. отчёт Evidently (метрики как в скрипте 2) ----------------
param = Report(
    metrics=[
        DataDriftPreset(
            num_method="ks",
            num_threshold=0.01,
            cat_method="psi",
            cat_threshold=0.35,
            drift_share=DRIFT_SHARE,
        )
    ]
).run(reference_data=ref, current_data=cur)
param.save_html("drift_report.html")

# ---------------- 3. извлечение count/share (fail loud, без тихих 0.0) ----------------
param_dict = param.dict()
count = param_dict["metrics"][0]["value"]["count"]
share = param_dict["metrics"][0]["value"]["share"]
detected = share >= DRIFT_SHARE
# ---------------- 3.* извлечение дрейфующих колонок ----------------
clean_list = []
for item in param_dict["metrics"][1:]:
    raw_id = item.get("metric_name") or item.get("metric_id", "")
    buff = raw_id[18:].split(",") + [str(round(item["value"], 4))]
    clean_list.append(
        [
            el.replace("method=", "").replace("threshold=", "").replace(")", "")
            for el in buff
        ]
    )

drift_list = []
for row in clean_list:
    if row[1] == "ks":
        if float(row[2]) > float(row[3]):
            drift_list.append(row)
    if row[1] == "psi":
        if float(row[2]) < float(row[3]):
            drift_list.append(row)

# ---------------- 4. артефакт в MinIO + XCom для Airflow ----------------
cfg = Config(
    signature_version="s3v4",
    s3={"addressing_style": "path"},
    request_checksum_calculation="when_required",
    response_checksum_validation="when_required",
)


def s3_client(endpoint: str):
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=ACCESS_SEC,
        region_name="us-east-1",
        config=cfg,
    )


key = f"reports/drift/dt={datetime.now(timezone.utc):%Y-%m-%d}/drift_report.html"

s3_client(INTERNAL).put_object(
    Bucket=BUCKET,
    Key=key,
    Body=Path("drift_report.html").read_bytes(),
    ContentType="text/html; charset=utf-8",
)

url = s3_client(PUBLIC).generate_presigned_url(
    "get_object", Params={"Bucket": BUCKET, "Key": key}, ExpiresIn=432000
)

payload = {
    "detected": bool(detected),
    "share": float(share),
    "count": int(count),
    "drift_columns": drift_list,
    "n_reference": int(len(ref)),
    "n_current": int(len(cur)),
    "s3_url": url,
}

xcom_path = Path("/airflow/xcom/return.json")
xcom_path.parent.mkdir(parents=True, exist_ok=True)
xcom_path.write_text(
    json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8"
)
