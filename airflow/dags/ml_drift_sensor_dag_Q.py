"""Дрифт -> переобучение -> оценка -> canary -> промоушен @champion. Airflow 3.2.x."""

import logging
import math
import time
from datetime import datetime, timedelta, timezone

import requests
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.sdk import BaseHook, PokeReturnValue, TriggerRule, dag, task, task_group
from kubernetes import client, config
from kubernetes.client import models as k8s
from kubernetes.client.rest import ApiException
from kubernetes.config.config_exception import ConfigException

task_log = logging.getLogger("airflow.task")

MLFLOW_TRACKING_URI = "http://169.58.244.233:5080"
DRY_RUN_PROMOTE = True  # True: canary гасится, @prod и рестарт прода пропускаются; TRUNCATE выполняется.
MAX_ERROR_RATIO = 0.01
MAX_P95_SECONDS = 0.50
OBSERVATION_SECONDS = 4200
TARGET_NS = "predict-service-ns"
# Полный адрес instant-query API. Проверь реальное имя сервиса: kubectl -n monitoring get svc.
PROM_URL = "http://prometheus-operated.monitoring.svc.cluster.local:9090/api/v1/query"
CANARY_DEPLOY = "fastapi-predict-canary"
PROD_DEPLOY = "fastapi-predict-deployment"

CANARY_SEL = f'namespace="{TARGET_NS}",pod=~".*canary.*"'
# or vector(0): без 5xx числитель пуст, и деление целиком вернуло бы пусто.
# Пустой знаменатель (нет трафика) -> пустой результат -> None, а не "ноль ошибок".
ERROR_QUERY = (
    f'(sum(rate(http_requests_total{{{CANARY_SEL},status=~"5.."}}[30m])) or vector(0))'
    f" / sum(rate(http_requests_total{{{CANARY_SEL}}}[30m]))"
)
LATENCY_QUERY = (
    "histogram_quantile(0.95, sum(rate("
    f"http_request_duration_seconds_bucket{{{CANARY_SEL}}}[30m])) by (le))"
)

DEFAULT_ARGS = {
    "owner": "mlops_team",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

COMMON_K8S_ARGS = {
    "namespace": "airflow",
    "env_from": [
        k8s.V1EnvFromSource(secret_ref=k8s.V1SecretEnvSource(name="mlops-secrets")),
        k8s.V1EnvFromSource(
            config_map_ref=k8s.V1ConfigMapEnvSource(name="mlops-config")
        ),
    ],
    "image_pull_policy": "IfNotPresent",
    "image_pull_secrets": [k8s.V1LocalObjectReference(name="gitlab-registry")],
    "do_xcom_push": True,  # в новых провайдерах default False: без него рушится вся цепочка XCom
    "startup_timeout_seconds": 300,
}

LIGHT_RESOURCES = k8s.V1ResourceRequirements(
    requests={"cpu": "500m", "memory": "1Gi"},
    limits={"cpu": "1000m", "memory": "2Gi"},
)
HEAVY_RESOURCES = k8s.V1ResourceRequirements(
    requests={"cpu": "2000m", "memory": "4Gi"},
    limits={"cpu": "4000m", "memory": "8Gi"},
)


def send_telegram_alert(message: str, conn_id: str = "telegram_default") -> None:
    """Best-effort: сбой Telegram не валит пайплайн. Токен — conn.password, chat_id — conn.host."""
    try:
        conn = BaseHook.get_connection(conn_id)
        requests.post(
            f"https://api.telegram.org/bot{conn.password}/sendMessage",
            json={"chat_id": conn.host, "text": message, "parse_mode": "HTML"},
            timeout=10,
        ).raise_for_status()
    except Exception:
        task_log.exception("Telegram-алерт не отправлен")


def notify_eval_result(
    header: str, eval_res: dict, drift_res: dict, train_res: dict
) -> None:
    eval_res, drift_res, train_res = eval_res or {}, drift_res or {}, train_res or {}
    share = drift_res.get("share")
    share_str = f"{share:.4f}" if isinstance(share, (int, float)) else "N/A"
    prod, new = train_res.get("prod_model", {}), train_res.get("new_model", {})
    message = (
        f"{header}\n"
        f"{eval_res.get('status', 'N/A')}.\n"
        f"champion: {prod.get('name')} v{prod.get('version')} VS "
        f"v{new.get('version')} {new.get('name')} :challenger\n"
        f"Доля дрейфующих колонок: {share_str}.\n"
        f"Список дрейфующих колонок: {drift_res.get('drift_columns', 'N/A')}.\n"
        f"URL активен 5 дней.\n"
        f"URL: {drift_res.get('s3_url', 'N/A')}"
    )
    send_telegram_alert(message)


def _load_k8s_config() -> None:
    try:
        config.load_incluster_config()
    except ConfigException:
        config.load_kube_config()  # локальный запуск / kind


def _get_apps_api() -> client.AppsV1Api:
    _load_k8s_config()
    return client.AppsV1Api()


def _query_prom(query: str) -> float | None:
    """None = нет данных (нет трафика/серий), а не "всё хорошо"."""
    resp = requests.get(PROM_URL, params={"query": query}, timeout=10)
    resp.raise_for_status()
    result = resp.json().get("data", {}).get("result", [])
    if not result:
        return None
    value = float(result[0]["value"][1])
    return None if math.isnan(value) else value


def _set_alias(model_name: str, alias: str, version: str) -> None:
    url = f"{MLFLOW_TRACKING_URI}/api/2.0/mlflow/registered-models/alias"
    resp = requests.post(
        url,
        json={"name": model_name, "alias": alias, "version": str(version)},
        timeout=10,
    )
    resp.raise_for_status()


def _cleanup_canary(model_name: str) -> None:
    _get_apps_api().patch_namespaced_deployment_scale(
        name=CANARY_DEPLOY, namespace=TARGET_NS, body={"spec": {"replicas": 0}}
    )
    url = f"{MLFLOW_TRACKING_URI}/api/2.0/mlflow/registered-models/alias"
    resp = requests.delete(
        url,
        json={"name": model_name, "alias": "canary"},
        timeout=10,
    )
    if resp.status_code != 404:
        resp.raise_for_status()


@dag(
    dag_id="synthetic_data_drift_and_retrain",
    default_args=DEFAULT_ARGS,
    schedule="45 13 * * *",
    start_date=datetime(2026, 11, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,  # два запуска не должны драться за один canary-деплоймент
    tags=["mlops", "drift", "retrain"],
)
def synthetic_data_drift_and_retrain():
    @task(task_id="get_ml_pipeline_image")
    def get_ml_pipeline_image() -> str:
        _load_k8s_config()
        try:
            cm = client.CoreV1Api().read_namespaced_config_map(
                name="ml-pipeline-image", namespace="airflow"
            )
        except ApiException as exc:
            raise RuntimeError(
                f"Ошибка чтения ConfigMap ml-pipeline-image: {exc}"
            ) from exc
        image_uri = (cm.data or {}).get("ML_PIPELINE_IMAGE")
        if not image_uri:
            raise RuntimeError(
                "Ключ ML_PIPELINE_IMAGE пуст или отсутствует в ConfigMap ml-pipeline-image"
            )
        return image_uri

    image_uri = get_ml_pipeline_image()

    detect_drift = KubernetesPodOperator(
        task_id="detect_drift",
        name="drift-detector",
        image=image_uri,
        cmds=["python", "/scripts/detect_drift.py"],
        container_resources=LIGHT_RESOURCES,
        **COMMON_K8S_ARGS,
    )

    @task.branch(task_id="branch_drift")
    def branch_drift(drift_res: dict | None) -> str:
        if drift_res and drift_res.get("detected"):
            return "train_new_model"
        return "send_telegram_no_drift"

    @task(task_id="send_telegram_no_drift")
    def send_telegram_no_drift(drift_res: dict | None) -> None:
        url = (drift_res or {}).get("s3_url", "N/A")
        send_telegram_alert(
            "Дрифта не обнаружено. Ждём следующего цикла.\n"
            "URL активен 5 дней.\n"
            f"URL: {url}"
        )

    train_model = KubernetesPodOperator(
        task_id="train_new_model",
        name="model-trainer",
        image=image_uri,
        cmds=["python", "/scripts/train_nw_mdl.py"],
        container_resources=HEAVY_RESOURCES,
        **COMMON_K8S_ARGS,
    )

    evaluate_model = KubernetesPodOperator(
        task_id="evaluate_model",
        name="model-evaluator",
        image=image_uri,
        cmds=["python", "/scripts/evaluate_mdl.py"],
        env_vars={
            "TRAIN_OUTPUT_JSON": "{{ ti.xcom_pull(task_ids='train_new_model') | tojson }}"
        },
        container_resources=LIGHT_RESOURCES,
        **COMMON_K8S_ARGS,
    )

    @task.branch(task_id="branch_eval")
    def branch_eval(eval_res: dict | None, drift_res: dict, train_res: dict) -> str:
        if eval_res and eval_res.get("is_better"):
            notify_eval_result("Дрифт обнаружен.", eval_res, drift_res, train_res)
            return "deploy_group.start_canary"
        return "send_telegram_model_worse"

    @task(task_id="send_telegram_model_worse")
    def send_telegram_model_worse(
        eval_res: dict | None, drift_res: dict, train_res: dict
    ) -> None:
        notify_eval_result(
            "Дрифт есть, но prod модель лучше.", eval_res, drift_res, train_res
        )

    @task_group(group_id="deploy_group")
    def deploy_pipeline(eval_res: dict, train_res: dict) -> None:
        @task(task_id="start_canary")
        def start_canary(eval_data: dict | None, train_data: dict | None) -> dict:
            if not eval_data or not eval_data.get("is_better"):
                raise ValueError("Модель не прошла оценку, деплой отменён.")
            new_model = (train_data or {}).get("new_model") or {}
            model_name, version = new_model.get("name"), new_model.get("version")
            if not model_name or version is None:
                raise ValueError("train_new_model не вернул new_model.name/version.")
            version = str(version)
            _set_alias(model_name, "canary", version)
            _get_apps_api().patch_namespaced_deployment_scale(
                name=CANARY_DEPLOY, namespace=TARGET_NS, body={"spec": {"replicas": 1}}
            )
            task_log.info("Canary запущен: %s v%s (1 реплика)", model_name, version)
            send_telegram_alert(f"Запущен Canary для {model_name} v{version}.")
            return {
                "model_name": model_name,
                "version": version,
                "start_ts": time.time(),
            }

        @task.sensor(
            task_id="monitor_canary_metrics",
            poke_interval=300,
            timeout=OBSERVATION_SECONDS + 600,
            mode="reschedule",
            retries=0,  # ретрай после таймаута удвоил бы окно наблюдения и отложил бы откат
        )
        def monitor_canary_metrics(canary_info: dict) -> PokeReturnValue:
            deadline_reached = (
                time.time() - canary_info["start_ts"] >= OBSERVATION_SECONDS
            )
            try:
                error_ratio = _query_prom(ERROR_QUERY)
                p95_latency = _query_prom(LATENCY_QUERY)
            except Exception as exc:
                task_log.warning("Ошибка опроса Prometheus: %s", exc)
                error_ratio = p95_latency = None
            if error_ratio is not None and error_ratio > MAX_ERROR_RATIO:
                return PokeReturnValue(
                    is_done=True,
                    xcom_value={
                        "passed": False,
                        "reason": f"5xx rate: {error_ratio:.2%}",
                    },
                )
            if p95_latency is not None and p95_latency > MAX_P95_SECONDS:
                return PokeReturnValue(
                    is_done=True,
                    xcom_value={
                        "passed": False,
                        "reason": f"p95 latency: {p95_latency:.3f}s",
                    },
                )
            if deadline_reached:
                if error_ratio is None or p95_latency is None:
                    return PokeReturnValue(
                        is_done=True,
                        xcom_value={
                            "passed": False,
                            "reason": "К концу окна нет метрик canary (нет трафика или Prometheus недоступен).",
                        },
                    )
                return PokeReturnValue(
                    is_done=True, xcom_value={"passed": True, "reason": "ok"}
                )
            return PokeReturnValue(is_done=False)

        @task(
            task_id="finalize_canary", trigger_rule=TriggerRule.ALL_DONE_MIN_ONE_SUCCESS
        )
        def finalize_canary(canary_info: dict | None, verdict: dict | None) -> None:
            # Единая точка промоушена/отката. ALL_DONE_MIN_ONE_SUCCESS (проверено по исходнику 3.2.2):
            # success+failed (таймаут сенсора) -> задача выполняется и откатывает canary;
            # любой skipped upstream (день без дрифта) -> задача чисто skipped, без пустых прогонов.
            if not canary_info:
                task_log.warning("Canary-метаданных нет, чистить нечего.")
                return
            model_name, version = canary_info["model_name"], str(canary_info["version"])
            passed = bool(verdict and verdict.get("passed"))
            _cleanup_canary(model_name)
            if not passed:
                reason = (
                    verdict.get("reason", "unknown")
                    if verdict
                    else "сенсор не вернул вердикт (timeout/ошибка)"
                )
                send_telegram_alert(f"Откат Canary {model_name} v{version}: {reason}")
                return
            if DRY_RUN_PROMOTE:
                task_log.info(
                    "[DRY-RUN] Canary %s v%s погашен. @prod и рестарт %s пропущены.",
                    model_name,
                    version,
                    PROD_DEPLOY,
                )
                send_telegram_alert(
                    f"[DRY-RUN] {model_name} v{version} прошла Canary и погашена. Вывод в Prod отключён флагом."
                )
                return
            _set_alias(model_name, "prod", version)
            restarted_at = datetime.now(timezone.utc).isoformat()
            _get_apps_api().patch_namespaced_deployment(
                name=PROD_DEPLOY,
                namespace=TARGET_NS,
                body={
                    "spec": {
                        "template": {
                            "metadata": {
                                "annotations": {
                                    "kubectl.kubernetes.io/restartedAt": restarted_at
                                }
                            }
                        }
                    }
                },
            )
            send_telegram_alert(f"{model_name} v{version} выведена в Prod (@prod).")

        @task(task_id="clear_postgres")
        def clear_postgres(verdict: dict | None) -> None:
            # Canary пройден -> цикл поиска дрифта начинается заново, TRUNCATE и в DRY-RUN тоже:
            # флаг блокирует только смену модели, а не сброс статистики.
            if not verdict or not verdict.get("passed"):
                task_log.info("TRUNCATE пропущен: canary не пройден.")
                return
            hook = PostgresHook(
                postgres_conn_id="postgres_main",
                options="-c lock_timeout=5000 -c statement_timeout=15000",
            )
            hook.run(
                "TRUNCATE TABLE trip_statistics;"
            )  # run() сам коммитит и закрывает соединение
            send_telegram_alert("Таблица trip_statistics очищена. Новый цикл начался.")

        canary_meta = start_canary(eval_res, train_res)
        verdict = monitor_canary_metrics(canary_meta)
        finalize_canary(canary_meta, verdict) >> clear_postgres(verdict)

    end = EmptyOperator(
        task_id="end", trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS
    )

    drift_data, train_data, eval_data = (
        detect_drift.output,
        train_model.output,
        evaluate_model.output,
    )
    drift_decision = branch_drift(drift_data)
    no_drift_task = send_telegram_no_drift(drift_data)
    eval_decision = branch_eval(eval_data, drift_data, train_data)
    worse_model_task = send_telegram_model_worse(eval_data, drift_data, train_data)
    deploy_group = deploy_pipeline(
        eval_data, train_data
    )  # без return декоратор вернёт саму группу

    drift_decision >> [no_drift_task, train_model]
    train_model >> evaluate_model >> eval_decision >> [worse_model_task, deploy_group]
    [no_drift_task, worse_model_task, deploy_group] >> end


synthetic_data_drift_and_retrain()
