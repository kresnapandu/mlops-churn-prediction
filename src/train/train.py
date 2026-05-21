"""Train XGBoost churn classifier and log to MLflow with SHAP explainability."""
import json
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend before any other matplotlib import
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
import shap
import yaml
from loguru import logger
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

PROCESSED_DIR = Path("data/processed")


def load_params(params_path: str = "params.yaml") -> dict:
    """Load and return the full params.yaml as a dict."""
    with open(params_path) as f:
        return yaml.safe_load(f)


def load_splits(processed_dir: Path = PROCESSED_DIR) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.Series, pd.Series
]:
    """Load pre-split feature matrices from data/processed/."""
    X_train = pd.read_parquet(processed_dir / "X_train.parquet")
    X_val = pd.read_parquet(processed_dir / "X_val.parquet")
    y_train = pd.read_parquet(processed_dir / "y_train.parquet").iloc[:, 0]
    y_val = pd.read_parquet(processed_dir / "y_val.parquet").iloc[:, 0]
    logger.info(
        "Loaded splits — train: {}, val: {}",
        len(X_train), len(X_val),
    )
    return X_train, X_val, y_train, y_val


def build_model(model_cfg: dict) -> XGBClassifier:
    """Instantiate XGBClassifier from params.yaml model section."""
    skip = {"algorithm"}
    hyperparams = {k: v for k, v in model_cfg.items() if k not in skip}
    return XGBClassifier(**hyperparams)


def compute_val_metrics(
    model: XGBClassifier,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> dict[str, float]:
    """Compute and return all validation metrics."""
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()

    return {
        "val_roc_auc": roc_auc_score(y_val, y_proba),
        "val_pr_auc": average_precision_score(y_val, y_proba),
        "val_f1": f1_score(y_val, y_pred),
        "val_precision": precision_score(y_val, y_pred),
        "val_recall": recall_score(y_val, y_pred),
        "val_tp": float(tp),
        "val_fp": float(fp),
        "val_tn": float(tn),
        "val_fn": float(fn),
    }


def log_shap(
    model: XGBClassifier,
    X_val: pd.DataFrame,
    sample_size: int = 500,
) -> None:
    """Compute SHAP values on a val sample, log importance JSON + summary PNG."""
    sample = X_val.iloc[:sample_size]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    mean_abs_shap = dict(
        zip(
            X_val.columns.tolist(),
            np.abs(shap_values).mean(axis=0).tolist(),
        )
    )
    # Sort descending for readability
    mean_abs_shap = dict(
        sorted(mean_abs_shap.items(), key=lambda kv: kv[1], reverse=True)
    )

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as tmp:
        json.dump(mean_abs_shap, tmp, indent=2)
        json_path = tmp.name
    mlflow.log_artifact(json_path, artifact_path="feature_importance_shap")
    Path(json_path).unlink(missing_ok=True)
    logger.info("Logged SHAP importance: {}", mean_abs_shap)

    fig, ax = plt.subplots(figsize=(8, 5))
    shap.summary_plot(shap_values, sample, show=False, plot_size=None)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        png_path = tmp.name
    plt.savefig(png_path, bbox_inches="tight", dpi=120)
    plt.close(fig)
    mlflow.log_artifact(png_path, artifact_path="shap_summary")
    Path(png_path).unlink(missing_ok=True)
    logger.info("Logged SHAP summary plot")


def train(params_path: str = "params.yaml") -> str:
    """Train the churn model on pre-split data and log everything to MLflow.

    Returns the MLflow run_id.
    """
    params = load_params(params_path)
    model_cfg = params["model"]
    mlflow_cfg = params["mlflow"]

    X_train, X_val, y_train, y_val = load_splits()

    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    with mlflow.start_run() as run:
        mlflow.xgboost.autolog(log_models=False)  # we log the model manually below

        model = build_model(model_cfg)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        logger.info("Training complete")

        val_metrics = compute_val_metrics(model, X_val, y_val)
        mlflow.log_metrics(val_metrics)
        logger.info(
            "Val — roc_auc: {:.4f}  pr_auc: {:.4f}  f1: {:.4f}  "
            "precision: {:.4f}  recall: {:.4f}",
            val_metrics["val_roc_auc"],
            val_metrics["val_pr_auc"],
            val_metrics["val_f1"],
            val_metrics["val_precision"],
            val_metrics["val_recall"],
        )
        logger.info(
            "Confusion matrix — TP: {}  FP: {}  TN: {}  FN: {}",
            int(val_metrics["val_tp"]),
            int(val_metrics["val_fp"]),
            int(val_metrics["val_tn"]),
            int(val_metrics["val_fn"]),
        )

        log_shap(model, X_val)

        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            input_example=X_val.iloc[:3],
        )

        run_id = run.info.run_id

    print(run_id)
    logger.info("MLflow run_id: {}", run_id)
    return run_id


if __name__ == "__main__":
    params_arg = sys.argv[1] if len(sys.argv) > 1 else "params.yaml"
    train(params_arg)
