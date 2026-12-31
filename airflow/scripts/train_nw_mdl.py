import json
import os
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool


def get_required_env(name: str) -> str:
    val = os.getenv(name)
    if not val:
        raise RuntimeError(f"Отсутствует обязательная переменная окружения: {name}")
    return val


# ---------------- КОНФИГУРАЦИЯ ----------------
PROD_MODEL_NAME = get_required_env("PROD_MODEL_NAME")
NEW_MODEL_NAME = get_required_env("NEW_MODEL_NAME")
EXPERIMENT_NAME = get_required_env("EXPERIMENT_NAME")
TRACKING_URI = get_required_env("MLFLOW_TRACKING_URI")

INTERNAL = get_required_env("MINIO_INTERNAL_URL")
PUBLIC = get_required_env("MINIO_PUBLIC_URL")
BUCKET = get_required_env("MINIO_BUCKET")
DRIFT_SHARE = float(os.getenv("DRIFT_SHARE", "0.2"))

ACCESS_KEY = get_required_env("AWS_ACCESS_KEY_ID")
ACCESS_SEC = get_required_env("AWS_SECRET_ACCESS_KEY")

raw_pg_uri = get_required_env("AIRFLOW_CONN_POSTGRES_MAIN")
db_url = raw_pg_uri.replace("postgresql://", "postgresql+psycopg://", 1).replace(
    "postgres://", "postgresql+psycopg://", 1
)

# ---------------- 1. ЗАГРУЗКА ДВУХ ДАТАСЕТОВ ----------------
# ---------------- 1.1 ЗАГРУЗКА ИЗ S3 MINIO ----------------
storage_options = {
    "key": ACCESS_KEY,
    "secret": ACCESS_SEC,
    "client_kwargs": {"endpoint_url": INTERNAL},
}
s3_path = "s3://reference-data-for-simulation/reference-dataframe-for-simulation-(1000,21).parquet"
ref = pd.read_parquet(s3_path, storage_options=storage_options)

# ---------------- 1.2 ЗАГРУЗКА ИЗ POSTGRESQL ----------------
# NullPool: соединение закрывается физически сразу после выхода из with
engine = create_engine(db_url, poolclass=NullPool, connect_args={"connect_timeout": 10})
try:
    with engine.connect() as conn:
        cur = pd.read_sql_query('SELECT * FROM "trip_statistics"', conn)
finally:
    engine.dispose()

# ---------------- 1.3 ПРОВЕРКА КОЛОНОК И ТИПОВ ----------------
if cur.empty:
    raise ValueError("Cur dataset is empty")
missing_in_cur = set(ref.columns) ^ set(cur.columns)
if missing_in_cur:
    raise ValueError(f"{missing_in_cur} - только в одном каком-то dataframe")
# ---------------- 1.3* ЕДИНЫЙ КОНТРАКТ ТИПОВ ----------------
# Основан на схеме PG (smallint/double precision/text) и генераторе данных.
INT_COLS = [
    "vendor_id",
    "passenger_count",
    "store_and_fwd_flag",
    "time_of_day",
    "is_weekend",
    "day_of_week",
    "expected_hourly_speed",
    "hour",
]
FLOAT_COLS = [
    "trip_duration",
    "distance_haversine_km",
    "distance_manhattan_km",
    "distance_euclidean_deg",
    "centroid_latitude",
    "centroid_longitude",
    "delta_latitude",
    "delta_longitude",
    "direction_bearing",
    "minute_of_day",  # float осознанно: генератор — rng.normal, значения дробные
    "estimated_duration_by_speed",
    "estimated_duration_by_speed_log",
]
TARGET_DTYPES = {
    **{c: "int64" for c in INT_COLS},
    **{c: "float64" for c in FLOAT_COLS},
    "vendor_passenger_interaction": "string",  # text; в X не попадает
}


def normalize_dtypes(df: pd.DataFrame, source: str) -> pd.DataFrame:
    df = df.copy()
    uncovered = set(df.columns) - set(TARGET_DTYPES)
    if uncovered:
        raise ValueError(f"{source}: колонки вне контракта типов: {uncovered}")
    for col, dtype in TARGET_DTYPES.items():
        s = df[col]
        if dtype in ("int64", "float64"):
            s = pd.to_numeric(s, errors="raise")  # Decimal/bool/строки-числа -> число
        if dtype == "int64":
            if s.isna().any():
                raise ValueError(f"{source}: NULL в целочисленной колонке '{col}'")
            df[col] = s.astype("int64")
        elif dtype == "float64":
            df[col] = s.astype("float64")
        else:
            df[col] = s.astype("string")
    return df


ref = normalize_dtypes(ref, "ref")
cur = normalize_dtypes(cur, "cur")
cur = cur[ref.columns]

diff_dtypes = ref.dtypes.compare(cur.dtypes)
if not diff_dtypes.empty:
    raise TypeError(f"Типы не совпали после нормализации:\n{diff_dtypes}")

# ---------------- 2. ОБЪЕДИНЕНИЕ ДВУХ DATAFRAME (PD.CONCAT) ----------------
df = pd.concat([ref, cur], ignore_index=True)
right_order = [
    "vendor_id",
    "passenger_count",
    "store_and_fwd_flag",
    "distance_haversine_km",
    "distance_manhattan_km",
    "distance_euclidean_deg",
    "centroid_latitude",
    "centroid_longitude",
    "delta_latitude",
    "delta_longitude",
    "direction_bearing",
    "hour",
    "day_of_week",
    "is_weekend",
    "minute_of_day",
    "time_of_day",
    "expected_hourly_speed",
    "estimated_duration_by_speed",
    "estimated_duration_by_speed_log",
    "vendor_passenger_interaction",
    "trip_duration",
]
df = df[right_order]

# ---------------- 3. ГОТОВИМ ДАННЫЕ ДЛЯ ОБУЧЕНИЯ И ТЕСТОВ ----------------
# 0. Применяем ко всему df до разбиения на train/val/test
df = df[(df["trip_duration"] >= 110) & (df["trip_duration"] <= 5552)].copy()

# 1. Удаляем таргет из признаков явно, чтобы случайно не оставить его в X
features_to_drop = ["pickup_datetime", "vendor_passenger_interaction", "trip_duration"]
X = df.drop(columns=[col for col in features_to_drop if col in df.columns])
y = df["trip_duration"]

# 2. Сплит (в идеале заменить на сплит по времени, если есть дата: - НЕ ДЕЛАЛ ПО ВРЕМНИ)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

# 3. Логарифмирование
y_train_log = np.log1p(y_train)
y_val_log = np.log1p(y_val)

# ---------------- 4.1 ОБУЧАЕМ НОВУЮ МОДЕЛЬ ----------------
# Настройка подключения к MLflow (передается через env variables в KubernetesPodOperator)
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

params = {
    "objective": "regression",
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "num_leaves": 6,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

trigger = "datadrift"
current_date = datetime.now().strftime("%Y.%m.%d-%H:%M")
run_name = f"retrain_{current_date}_{trigger}"

with mlflow.start_run(run_name=run_name) as run:
    # Логируем параметры и метаданные
    mlflow.log_params(params)
    mlflow.log_param("df_rows", X.shape[0])
    mlflow.log_param("df_cols", X.shape[1])

    new_model = lgb.LGBMRegressor(**params)
    new_model.fit(
        X_train,
        y_train_log,
        eval_set=[(X_val, y_val_log)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    # ---------------- 4.2 ПРЕДСКАЗАНИЕ И ОЦЕНКА ----------------
    y_pred_log = new_model.predict(X_test)
    y_pred_original = np.expm1(y_pred_log)
    new_model_metrics = {
        "rmsle": round(root_mean_squared_error(np.log1p(y_test), y_pred_log), 4),
        "mae": round(mean_absolute_error(y_test, y_pred_original), 4),
        "r2": round(r2_score(y_test, y_pred_original), 4),
    }
    mlflow.log_metrics(new_model_metrics)

    # ---------------- 4.3 СОХРАНЯЕМ МОДЕЛЬ С СИГНАТУРОЙ (СХЕМОЙ ВХОДНЫХ/ВЫХОДНЫХ ДАННЫХ) ----------------
    signature = infer_signature(X_train, y_pred_log)
    model_info = mlflow.lightgbm.log_model(
        lgb_model=new_model,
        artifact_path="model",  # или name="model" на новых версиях mlflow
        signature=signature,
        # input_example=X_train.iloc[:5],
        registered_model_name=NEW_MODEL_NAME,
    )

# ---------------- 5. ТЕСТИРУЕМ СТАРУЮ @PROD МОДЕЛь ----------------
# ---------------- 5.1 ПРЕДСКАЗАНИЕ И ОЦЕНКА ----------------
client = MlflowClient(tracking_uri=TRACKING_URI)
try:
    prod_model = mlflow.lightgbm.load_model(f"models:/{PROD_MODEL_NAME}@prod")
    prod_model_info = client.get_model_version_by_alias(
        name=PROD_MODEL_NAME, alias="prod"
    )

except MlflowException as e:
    print(f"Модель {PROD_MODEL_NAME}@prod не найдена ({e})")
    payload = {"status": f"Error: {str(e)}"}

else:
    y_pred_log = prod_model.predict(X_test)
    y_pred_original = np.expm1(y_pred_log)

    # ---------------- 6. ЕДИНЫЙ PAYLOAD, ОДНА ЗАПИСЬ В XCOM ----------------
    payload = {
        "new_model": {
            "name": NEW_MODEL_NAME,
            "run_id": run.info.run_id,
            "version": str(model_info.registered_model_version),  # "4", не угадываем
            "model_uri": model_info.model_uri,  # точный адрес артефакта
        },
        "prod_model": {
            "name": prod_model_info.name or "No data",  # "my_best_model"
            "version": prod_model_info.version or "No data",  # "3"
            "run_id": prod_model_info.run_id
            or "No data",  # Вернет None вместо падения, если рана нет
            "rmsle": round(root_mean_squared_error(np.log1p(y_test), y_pred_log), 4),
            "mae": round(mean_absolute_error(y_test, y_pred_original), 4),
            "r2": round(r2_score(y_test, y_pred_original), 4),
        },
    }
finally:
    xcom_path = Path("/airflow/xcom/return.json")
    xcom_path.parent.mkdir(parents=True, exist_ok=True)
    xcom_path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
