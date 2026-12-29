import json
import os
import sys
from pathlib import Path

from mlflow.tracking import MlflowClient


def get_metric(run_id: str, metric_name: str = "rmsle") -> float:
    if not run_id:
        raise ValueError("RUN_ID is empty or not provided")
    client = MlflowClient()
    run = client.get_run(run_id)
    metrics = run.data.metrics
    if metric_name not in metrics:
        raise KeyError(
            f"Metric '{metric_name}' not found in run '{run_id}'. Available: {list(metrics.keys())}"
        )
    return float(metrics[metric_name])


if __name__ == "__main__":
    try:
        eval_result = {"is_better": False, "status": "Error"}

        train_output = json.loads(os.environ.get("TRAIN_OUTPUT_JSON", "{}"))

        prodmodel_rmsle = train_output.get("prod_model").get("rmsle")

        newmodel_runid = train_output.get("new_model").get("run_id")
        newmodel_rmsle = get_metric(newmodel_runid, "rmsle")

    except Exception:
        sys.exit(1)
    else:
        if newmodel_rmsle < prodmodel_rmsle:
            delta = round((prodmodel_rmsle - newmodel_rmsle) / prodmodel_rmsle, 4) * 100
            if delta > 1:
                eval_result = {
                    "is_better": True,
                    "status": f"Прирост качества существенный: {delta}%",
                }
            else:
                eval_result = {
                    "is_better": False,
                    "status": f"Прирост есть, но он меньше 1%: {delta}%",
                }
        else:
            eval_result = {
                "is_better": False,
                "status": f"Новая модель предскащывает хуже или также: {newmodel_rmsle}vs{prodmodel_rmsle}",
            }

    finally:
        xcom_path = Path("/airflow/xcom/return.json")
        xcom_path.parent.mkdir(parents=True, exist_ok=True)
        xcom_path.write_text(
            json.dumps(eval_result, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
