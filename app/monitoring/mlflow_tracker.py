"""
app/monitoring/mlflow_tracker.py

Log every Text-to-SQL query attempt to MLflow.
Each query is a separate MLflow run tagged with question hash, SQL, latency,
attempt count, and success/failure — giving a full production audit trail.

Also exposes check_drift() for the nightly accuracy alert.
"""
from __future__ import annotations

import hashlib
import time
from contextlib import suppress
from typing import Optional

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_mlflow_available = False
_experiment_id: Optional[str] = None


def _init_mlflow():
    """Lazy MLflow initialisation — avoids import errors if mlflow not installed."""
    global _mlflow_available, _experiment_id
    if _mlflow_available:
        return True
    try:
        import mlflow
        settings = get_settings()
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        experiment = mlflow.get_experiment_by_name(settings.mlflow_experiment_name)
        if experiment is None:
            _experiment_id = mlflow.create_experiment(settings.mlflow_experiment_name)
        else:
            _experiment_id = experiment.experiment_id
        _mlflow_available = True
        logger.info(
            "MLflow initialised | uri=%s | experiment=%s",
            settings.mlflow_tracking_uri,
            settings.mlflow_experiment_name,
        )
        return True
    except Exception as exc:
        logger.warning("MLflow unavailable — skipping tracking: %s", exc)
        return False


def log_query(
    question: str,
    sql: str,
    attempts: int,
    success: bool,
    latency_ms: float,
    error: str = "",
) -> None:
    """
    Log a single query result as an MLflow run.

    Tags:
        question_hash   — SHA-256 of normalised question (for deduplication)
        success         — "true" | "false"
        error_type      — first word of error message if failure

    Metrics:
        attempts        — number of correction loop attempts
        latency_ms      — end-to-end latency in milliseconds
    """
    if not _init_mlflow():
        return

    with suppress(Exception):
        import mlflow

        question_hash = hashlib.sha256(question.strip().lower().encode()).hexdigest()[:16]

        with mlflow.start_run(experiment_id=_experiment_id):
            mlflow.set_tags({
                "question_hash": question_hash,
                "success": str(success).lower(),
                "model": get_settings().llm_model,
            })
            mlflow.log_params({
                "question_preview": question[:200],
                "sql_preview": sql[:500],
                "error_preview": error[:200] if error else "",
            })
            mlflow.log_metrics({
                "attempts": float(attempts),
                "latency_ms": latency_ms,
                "success_flag": 1.0 if success else 0.0,
            })


def check_drift(window_hours: int = 24, alert_threshold: float = 0.85) -> dict:
    """
    Query MLflow for runs in the last `window_hours` and compute execution accuracy.
    Prints a WARNING if accuracy drops below alert_threshold.

    Returns:
        dict with keys: total_runs, successful_runs, execution_accuracy, alert_fired
    """
    if not _init_mlflow():
        return {"error": "MLflow not available"}

    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        import pandas as pd

        client = MlflowClient()
        cutoff_ms = int((time.time() - window_hours * 3600) * 1000)

        runs = client.search_runs(
            experiment_ids=[_experiment_id],
            filter_string=f"attributes.start_time > {cutoff_ms}",
            max_results=10000,
        )

        if not runs:
            return {"total_runs": 0, "message": "No runs in window"}

        total = len(runs)
        successful = sum(
            1 for r in runs
            if r.data.tags.get("success") == "true"
        )
        accuracy = successful / total if total > 0 else 0.0
        alert_fired = accuracy < alert_threshold

        result = {
            "total_runs": total,
            "successful_runs": successful,
            "execution_accuracy": round(accuracy, 4),
            "alert_fired": alert_fired,
            "window_hours": window_hours,
        }

        if alert_fired:
            logger.warning(
                "⚠️  DRIFT ALERT: Execution accuracy %.1f%% < threshold %.1f%% "
                "over last %dh (%d/%d queries succeeded)",
                accuracy * 100, alert_threshold * 100,
                window_hours, successful, total,
            )
        else:
            logger.info(
                "Drift check OK: %.1f%% accuracy over last %dh (%d/%d)",
                accuracy * 100, window_hours, successful, total,
            )

        return result

    except Exception as exc:
        logger.error("Drift check failed: %s", exc, exc_info=True)
        return {"error": str(exc)}


# ── CLI: python -m app.monitoring.mlflow_tracker ───────────────────────────────
if __name__ == "__main__":
    import json
    print("Running drift check (last 24h)...")
    result = check_drift()
    print(json.dumps(result, indent=2))
