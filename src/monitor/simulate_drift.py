"""Simulate a realistic post-holiday drift scenario for demo and portfolio purposes."""
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

FEATURE_COLS = [
    "total_orders",
    "total_spend",
    "avg_review_score",
    "avg_delivery_delay_days",
    "unique_categories",
    "cancel_rate",
]

REFERENCE_PATH = Path("data/processed/drift_reference.parquet")


def generate_reference_data(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic reference data matching Olist feature distributions."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "total_orders": rng.poisson(lam=3, size=n).astype(float),
        "total_spend": rng.lognormal(mean=5.0, sigma=1.0, size=n),
        "avg_review_score": np.clip(rng.normal(loc=4.1, scale=0.8, size=n), 1.0, 5.0),
        "avg_delivery_delay_days": rng.normal(loc=0.0, scale=3.0, size=n),
        "unique_categories": rng.poisson(lam=2, size=n).astype(float),
        "cancel_rate": rng.beta(a=1, b=20, size=n),
    })


def generate_drifted_data(n: int = 500, seed: int = 99) -> pd.DataFrame:
    """Generate post-holiday drifted data: spending spike, logistics stress, dissatisfaction."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "total_orders": rng.poisson(lam=3, size=n).astype(float),
        "total_spend": rng.lognormal(mean=5.0, sigma=1.0, size=n) * 1.8,
        "avg_review_score": np.clip(
            rng.normal(loc=4.1, scale=0.8, size=n) - 0.5, 1.0, 5.0
        ),
        "avg_delivery_delay_days": rng.normal(loc=0.0, scale=3.0, size=n) + 5.0,
        "unique_categories": rng.poisson(lam=2, size=n).astype(float),
        "cancel_rate": rng.beta(a=1, b=20, size=n),
    })
    return df


def run_simulation(
    reference_path: Path = REFERENCE_PATH,
    batch_size: int = 500,
) -> list[str]:
    """Feed drifted samples to DriftDetector and return the list of drifted feature names.

    Imports DriftDetector inline to avoid a circular dependency at module level.
    """
    # Inline import: DriftDetector requires the reference parquet to already exist
    from src.serve.drift_detector import DriftDetector  # noqa: PLC0415

    reference = pd.read_parquet(reference_path)
    drifted = generate_drifted_data(n=batch_size)

    detector = DriftDetector(
        reference_data_path=str(reference_path),
        threshold=0.05,
    )

    logger.info("Feeding {} drifted samples to DriftDetector...", len(drifted))
    for _, row in drifted.iterrows():
        detector.add_sample(row[FEATURE_COLS].tolist())

    drift_results = detector.check_drift()

    triggered = [feat for feat, v in drift_results.items() if v["is_drift"]]

    for feat, v in drift_results.items():
        status = "DRIFT" if v["is_drift"] else "ok"
        logger.info(
            "  {:35s} KS={:.4f}  p={:.4f}  [{}]",
            feat, v["statistic"], v["p_value"], status,
        )

    if triggered:
        logger.warning("Drift alert triggered for: {}", triggered)
    else:
        logger.info("No drift detected in any feature")

    return triggered


if __name__ == "__main__":
    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Generating reference data (n=1000)...")
    reference = generate_reference_data(n=1000)
    reference.to_parquet(REFERENCE_PATH, index=False)
    logger.info("Reference data saved → {}", REFERENCE_PATH)

    logger.info("Generating drifted data (n=500, post-holiday scenario)...")
    drifted = generate_drifted_data(n=500)

    logger.info("Reference stats (mean):\n{}", reference[FEATURE_COLS].mean().to_string())
    logger.info("Drifted stats (mean):\n{}", drifted[FEATURE_COLS].mean().to_string())

    triggered = run_simulation(reference_path=REFERENCE_PATH)

    print("\n--- Drift Simulation Results ---")
    print(f"Features that triggered drift alert: {triggered if triggered else 'none'}")
    print(f"Total drifted: {len(triggered)} / {len(FEATURE_COLS)}")
