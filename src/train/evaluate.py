"""Quality gate: register and promote churn model if it beats the champion."""
import sys

import mlflow
import yaml
from loguru import logger
from mlflow.tracking import MlflowClient

MODEL_NAME = "ChurnPredictionModel"


def load_params(params_path: str = "params.yaml") -> dict:
    """Load and return the full params.yaml as a dict."""
    with open(params_path) as f:
        return yaml.safe_load(f)


def get_champion_metrics(client: MlflowClient, model_name: str) -> dict:
    """Return metrics for the current Production model version, or {} if none exists."""
    try:
        versions = client.get_latest_versions(model_name, stages=["Production"])
    except mlflow.exceptions.MlflowException:
        return {}

    if not versions:
        return {}

    run = client.get_run(versions[0].run_id)
    return dict(run.data.metrics)


def register_model(run_id: str, model_name: str) -> str:
    """Register the model artifact from run_id to the MLflow registry; return version."""
    result = mlflow.register_model(
        model_uri=f"runs:/{run_id}/model",
        name=model_name,
    )
    logger.info(
        "Registered '{}' version {} from run {}", model_name, result.version, run_id
    )
    return result.version


def promote_if_better(
    run_id: str,
    model_name: str,
    params_path: str = "params.yaml",
) -> bool:
    """Promote model to Staging if it clears the absolute floor AND beats the champion.

    Gate (both conditions required):
      1. new_metric >= quality_gate.min_val_roc_auc  (absolute floor)
      2. new_metric - champion_metric >= quality_gate.min_improvement  (delta vs champion)
         — waived when no champion exists (first run goes straight to Staging)

    Returns True if promoted, False otherwise.
    """
    params = load_params(params_path)
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])

    gate = params["quality_gate"]
    primary_metric: str = gate["primary_metric"]       # e.g. "val_roc_auc"
    min_absolute: float = gate["min_val_roc_auc"]
    min_improvement: float = gate["min_improvement"]

    client = MlflowClient()

    new_metrics = dict(client.get_run(run_id).data.metrics)
    new_score: float = new_metrics.get(primary_metric, 0.0)

    # --- absolute floor ---
    if new_score < min_absolute:
        logger.info(
            "New {}: {:.4f} vs Champion: — — REJECTED (below floor {:.4f})",
            primary_metric, new_score, min_absolute,
        )
        return False

    champion_metrics = get_champion_metrics(client, model_name)

    # --- no champion: promote directly ---
    if not champion_metrics:
        version = register_model(run_id, model_name)
        client.transition_model_version_stage(
            name=model_name, version=version, stage="Staging"
        )
        logger.info(
            "New {}: {:.4f} vs Champion: none — PROMOTED (first model)",
            primary_metric, new_score,
        )
        return True

    # --- delta gate ---
    champion_score: float = champion_metrics.get(primary_metric, 0.0)
    delta: float = new_score - champion_score

    promoted = delta >= min_improvement
    label = "PROMOTED" if promoted else "REJECTED"
    logger.info(
        "New {}: {:.4f} vs Champion: {:.4f} (delta={:+.4f}, required>={:.4f}) — {}",
        primary_metric, new_score, champion_score, delta, min_improvement, label,
    )

    if promoted:
        version = register_model(run_id, model_name)
        client.transition_model_version_stage(
            name=model_name, version=version, stage="Staging"
        )
        logger.info("Version {} transitioned to Staging", version)

    return promoted


if __name__ == "__main__":
    if len(sys.argv) < 2:
        logger.error("Usage: python -m src.train.evaluate <run_id> [params_path]")
        sys.exit(1)
    run_id_arg = sys.argv[1]
    params_arg = sys.argv[2] if len(sys.argv) > 2 else "params.yaml"
    result = promote_if_better(run_id_arg, MODEL_NAME, params_arg)
    sys.exit(0 if result else 1)
