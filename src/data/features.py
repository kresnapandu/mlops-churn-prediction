"""Feature engineering pipeline for Olist churn prediction."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "total_orders",
    "total_spend",
    "avg_review_score",
    "avg_delivery_delay_days",
    "unique_categories",
    "cancel_rate",
]
TARGET_COL = "label"

PROCESSED_DIR = Path("data/processed")
DEFAULT_PIPELINE_PATH = Path("models/feature_pipeline.pkl")


def load_params(params_path: str = "params.yaml") -> dict:
    """Load and return params.yaml."""
    with open(params_path) as f:
        return yaml.safe_load(f)


def build_feature_pipeline() -> Pipeline:
    """Return an unfitted sklearn pipeline: median imputer → standard scaler."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def fit_and_transform(
    df: pd.DataFrame,
    pipeline_path: str | Path = DEFAULT_PIPELINE_PATH,
    params_path: str = "params.yaml",
) -> dict[str, pd.DataFrame | pd.Series]:
    """Split data, fit pipeline on train split only, save pipeline + all splits.

    Returns a dict with keys: X_train, X_val, X_test, y_train, y_val, y_test.
    """
    params = load_params(params_path)
    data_cfg = params["data"]
    model_cfg = params["model"]
    test_size: float = data_cfg["test_size"]
    val_size: float = data_cfg["val_size"]
    random_state: int = model_cfg["random_state"]

    missing_cols = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input DataFrame missing required columns: {missing_cols}")
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in DataFrame")

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()

    # val_size is expressed as a fraction of the full dataset; adjust for first split
    val_ratio_of_trainval = val_size / (1.0 - test_size)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_ratio_of_trainval,
        random_state=random_state,
        stratify=y_trainval,
    )
    logger.info(
        "Split sizes — train: {}, val: {}, test: {}",
        len(X_train), len(X_val), len(X_test),
    )

    pipeline = build_feature_pipeline()
    X_train_t = pipeline.fit_transform(X_train)
    X_val_t = pipeline.transform(X_val)
    X_test_t = pipeline.transform(X_test)
    logger.info("Pipeline fitted on train split ({} rows)", len(X_train))

    pipeline_path = Path(pipeline_path)
    pipeline_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pipeline_path, "wb") as f:
        pickle.dump(pipeline, f)
    logger.info("Pipeline saved → {}", pipeline_path)

    splits = {
        "X_train": _to_df(X_train_t, FEATURE_COLS),
        "X_val": _to_df(X_val_t, FEATURE_COLS),
        "X_test": _to_df(X_test_t, FEATURE_COLS),
        "y_train": y_train.reset_index(drop=True),
        "y_val": y_val.reset_index(drop=True),
        "y_test": y_test.reset_index(drop=True),
    }

    _save_splits(splits)

    churn_rate = y_train.mean()
    logger.info(
        "Train churn rate: {:.1f}%  →  scale_pos_weight ≈ {:.2f}",
        churn_rate * 100,
        (1 - churn_rate) / churn_rate,
    )
    return splits


def transform_only(
    df: pd.DataFrame,
    pipeline_path: str | Path = DEFAULT_PIPELINE_PATH,
) -> np.ndarray:
    """Load a fitted pipeline and transform df[FEATURE_COLS]. Does not refit."""
    pipeline_path = Path(pipeline_path)
    if not pipeline_path.exists():
        raise FileNotFoundError(f"Pipeline not found: {pipeline_path}")

    with open(pipeline_path, "rb") as f:
        pipeline: Pipeline = pickle.load(f)

    missing_cols = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input DataFrame missing required columns: {missing_cols}")

    return pipeline.transform(df[FEATURE_COLS])


def _to_df(array: np.ndarray, columns: list[str]) -> pd.DataFrame:
    """Wrap a numpy array in a DataFrame with the original column names."""
    return pd.DataFrame(array, columns=columns)


def _save_splits(splits: dict[str, pd.DataFrame | pd.Series]) -> None:
    """Persist all six split artefacts as Parquet files under data/processed/."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in splits.items():
        path = PROCESSED_DIR / f"{name}.parquet"
        if isinstance(data, pd.Series):
            data.to_frame().to_parquet(path, index=False)
        else:
            data.to_parquet(path, index=False)
        logger.info("Saved {} → {}", name, path)


if __name__ == "__main__":
    input_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/dataset.parquet"
    pipeline_path = sys.argv[2] if len(sys.argv) > 2 else str(DEFAULT_PIPELINE_PATH)

    df = pd.read_parquet(input_path)
    logger.info("Loaded {}: {} rows × {} cols", input_path, len(df), len(df.columns))
    fit_and_transform(df, pipeline_path=pipeline_path)
