# Classic DevOps / MLOps Infrastructure Project

Проект сквозного MLOps-контура: от обучения моделей до production-ready сервиса предсказаний.





## Живое демо (Live Demo — Read-Only)

Проект развёрнут в Kubernetes (KinD) с автоматическим переобучением модели при дрейфе данных и канареечным релизом (Canary Release). Все интерфейсы открыты в режиме **только для просмотра (Read-Only)**:

| Сервис | Ссылка | Доступ | Что можно посмотреть |
| :--- | :--- | :--- | :--- |
| **Inference API (Swagger UI)** | [predict.169.58.244.233.nip.io](http://predict.169.58.244.233.nip.io/) | Без авторизации (Rate limit: 5 RPS) | Отправить тестовый POST-запрос на `/predict` и получить прогноз длительности поездки от актуальной `@prod`-модели. |
| **Мониторинг (Grafana)** | [grafana.169.58.244.233.nip.io](http://grafana.169.58.244.233.nip.io/d/fastapi-canary-obs/fastapi-observability-and-canary) | Анонимный вход (`Viewer`) | Дашборд **FastAPI Observability & Canary**: распределение трафика `prod` vs `canary`, p95 latency, процент ошибок, доля дрейфующих признаков и метрики генератора данных. |
| **Оркестрация (Airflow 3)** | [airflow.169.58.244.233.nip.io](http://airflow.169.58.244.233.nip.io/) | Логин: `demo`<br>Пароль: `DemoViewOnly` (роль `Viewer`) | DAG **`synthetic_data_drift_and_retrain`**: граф пайплайна, изолированный запуск шагов в `KubernetesPodOperator`, логи Evidently/LightGBM и логику автоотката Canary по метрикам Prometheus. |





## 🏗 Стек технологий
* **ML Pipeline**: `Python 3.11`, `LightGBM`, `XGBoost`, `Scikit-Learn`.
* **Окружение и зависимости**: `uv` (Rust-менеджер пакетов).
* **Версионирование данных**: `DVC` (Data Version Control).
* **Инфраструктура**: `MLflow Server` + `PostgreSQL` (трекинг), `MinIO Enterprise` (S3-хранилище).
* **Inference API**: `FastAPI` (микросервис) + `Jinja2` (UI-страница).
* **Качество кода**: `pre-commit` хуки (`black`, `isort`).





# Taxi Trip Duration Prediction — End-to-End MLOps Platform

[![Python](https://shields.io)](https://python.org)
[![FastAPI](https://shields.io)](https://tiangolo.com)
[![Airflow](https://shields.io)](https://apache.org)
[![Kubernetes](https://shields.io)](https://kubernetes.io)
[![MLflow](https://shields.io)](https://mlflow.org)
[![Prometheus](https://shields.io)](https://prometheus.io)
[![GitLab CI](https://shields.io)](https://gitlab.com)

> **Production-like MLOps-платформа** для прогнозирования длительности поездок такси с автоматической детекцией дрейфа данных (Data Drift), переобучением модели в изолированных подах Kubernetes и безопасной канареечной выкаткой (Canary Release) под контролем SLA-метрик.

---

## 🏗 Архитектура и поток данных

```mermaid
flowchart LR
    Sim[Traffic & Data Simulator] -->|POST /predict| Ing[Ingress Nginx]
    Ing -->|Traffic Split| Prod[FastAPI Prod]
    Ing -.->|Canary Traffic| Can[FastAPI Canary]
    Sim -->|Batch Logs| PG[(PostgreSQL)]

    subgraph K8s [Kubernetes Cluster / Airflow 3]
        direction TB
        AF[Airflow Scheduler] -->|KubernetesPodOperator| Drift[1. Evidently Drift Check]
        Drift -->|Drift Detected| Train[2. LightGBM Retrain]
        Train --> Eval[3. Champion vs Challenger]
        Eval -->|Better| Canary[4. Canary Rollout & PromQL SLA]
    end

    PG --> Drift
    Train -->|Artifacts & Registry| MLF[MLflow + MinIO S3]
    MLF -->|@prod| Prod
    MLF -->|@canary| Can
    Prod & Can -->|/metrics| Prom[Prometheus + Grafana]
    Prom -->|5xx & p95 Check| Canary
    Canary -->|Alerts| TG[Telegram Bot]
```

<details>
<summary><b>Подробное описание этапов пайплайна (нажмите, чтобы развернуть)</b></summary>

1. **Сбор и симуляция трафика:** генератор отправляет батчи запросов на `Ingress` (маршрутизация на `prod` и `canary`) и пишет статистику поездок в `PostgreSQL`.
2. **Детекция дрейфа (`detect_drift`):** Airflow запускает изолированный под, который сверяет свежие данные из БД с референсом из `MinIO` через `Evidently`, публикует метрики дрейфа в `Prometheus` и сохраняет HTML-отчёт в S3.
3. **Переобучение и оценка (`train` → `evaluate`):** при превышении порога дрейфа обучается новая модель `LightGBM`, регистрируется в `MLflow` и сравнивается с текущей `@prod`-моделью.
4. **Canary Release и автооткат:** если новая модель лучше, она получает алиас `@canary`, поднимается 1 реплика `fastapi-predict-canary`, и сенсор Airflow отслеживает `5xx error rate < 1%` и `p95 latency < 0.5s` в `Prometheus` с уведомлениями в Telegram.

</details>

---

## 🛠 Стек технологий

| Слой системы | Инструменты | Назначение в проекте |
| :--- | :--- | :--- |
| **ML & Data Quality** | `Python 3.11`, `LightGBM`, `Scikit-Learn`, `Evidently`, `PyArrow` | Обучение градиентного бустинга, валидация типов и расчёт статистического дрейфа признаков. |
| **Оркестрация и CI/CD** | `Apache Airflow 3.2`, `GitLab CI`, `Kaniko`, `uv` | Запуск ML-шагов в эфемерных подах K8s, детерминированная сборка образов без root и деплой манифестов. |
| **Инфраструктура** | `Kubernetes (KinD)`, `Helm`, `Ingress-Nginx` | Изоляция сервисов по namespace, маршрутизация трафика и защита эндпоинтов через Rate Limiting. |
| **Хранение и Registry** | `MLflow Model Registry`, `MinIO (S3)`, `PostgreSQL` | Версионирование моделей с алиасами (`@prod`, `@canary`), хранение артефактов и логов инференса. |
| **Observability** | `Prometheus`, `Grafana`, `Telegram Bot API` | Сбор метрик инференса и дрейфа в реальном времени, дашборды SLA и алертинг по этапам релиза. |
