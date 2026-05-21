import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import httpx
import numpy as np
import pandas as pd
import yaml
from loguru import logger
from scipy.stats import ks_2samp

DRIFT_LOG_PATH = Path("drift_log.jsonl")


def _load_params(params_path: str = "params.yaml") -> dict:
    """Load and return params.yaml."""
    with open(params_path) as f:
        return yaml.safe_load(f)


class DriftDetector:
    """Detects feature drift by comparing a live request buffer against reference data."""

    def __init__(self, reference_data_path: str, threshold: float = 0.05) -> None:
        params = _load_params()
        drift_cfg = params["drift"]

        self._threshold: float = threshold
        self._check_every: int = drift_cfg["check_every_n_requests"]
        self._lock = threading.Lock()
        self._buffer: List[List[float]] = []
        self._request_count: int = 0

        ref_df = pd.read_parquet(reference_data_path)
        # Drop label column if present — we only drift-check features
        ref_df = ref_df.drop(columns=["label"], errors="ignore")
        self._feature_names: List[str] = ref_df.columns.tolist()
        self._reference: np.ndarray = ref_df.values
        logger.info(
            "DriftDetector initialised: {} reference rows, {} features, "
            "threshold={}, check_every={}",
            len(self._reference),
            len(self._feature_names),
            self._threshold,
            self._check_every,
        )

    def add_sample(self, features: List[float]) -> None:
        """Append one feature vector to the buffer; trigger a drift check if due."""
        with self._lock:
            self._buffer.append(features)
            self._request_count += 1
            should_check = self._request_count % self._check_every == 0

        if should_check:
            # Run in a daemon thread so the API response is never blocked
            threading.Thread(target=self._run_check, daemon=True).start()

    def check_drift(self) -> dict:
        """Run KS-test for each feature. Returns {feature: {statistic, p_value, is_drift}}."""
        with self._lock:
            buffer_snapshot = list(self._buffer)

        if not buffer_snapshot:
            logger.warning("check_drift called with an empty buffer")
            return {}

        live = np.array(buffer_snapshot)
        results: dict = {}

        for i, name in enumerate(self._feature_names):
            ref_col = self._reference[:, i]
            live_col = live[:, i]
            stat, p_value = ks_2samp(ref_col, live_col)
            is_drift = bool(p_value < self._threshold)
            results[name] = {
                "statistic": float(stat),
                "p_value": float(p_value),
                "is_drift": is_drift,
            }

        drifted = [f for f, v in results.items() if v["is_drift"]]
        if drifted:
            logger.warning(
                "Drift detected in {} feature(s): {}",
                len(drifted),
                {f: f"p={results[f]['p_value']:.4f}" for f in drifted},
            )
        else:
            logger.info(
                "No drift detected across {} features (buffer size={})",
                len(self._feature_names),
                len(buffer_snapshot),
            )

        return results

    def reset_buffer(self) -> None:
        """Clear the live request buffer."""
        with self._lock:
            self._buffer.clear()
        logger.info("Drift buffer reset")

    def _run_check(self) -> None:
        """Internal: check drift, log results, trigger retrain if needed."""
        drift_info = self.check_drift()
        _append_drift_log(drift_info)

        any_drift = any(v["is_drift"] for v in drift_info.values())
        if any_drift:
            trigger_retrain_webhook(drift_info)

        self.reset_buffer()


def _append_drift_log(drift_info: dict) -> None:
    """Append a timestamped drift result to drift_log.jsonl."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "results": drift_info,
    }
    with open(DRIFT_LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")
    logger.debug("Drift result appended to {}", DRIFT_LOG_PATH)


def trigger_retrain_webhook(drift_info: dict) -> None:
    """POST a repository_dispatch event to GitHub to trigger a retrain workflow."""
    token = os.environ.get("GITHUB_TOKEN")
    repo = os.environ.get("GITHUB_REPOSITORY")  # e.g. "org/repo"

    if not token:
        logger.error("GITHUB_TOKEN env var not set — skipping retrain webhook")
        return
    if not repo:
        logger.error("GITHUB_REPOSITORY env var not set — skipping retrain webhook")
        return

    url = f"https://api.github.com/repos/{repo}/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    drifted_features = [f for f, v in drift_info.items() if v["is_drift"]]
    payload = {
        "event_type": "drift-detected",
        "client_payload": {
            "drifted_features": drifted_features,
            "feature_count": len(drifted_features),
        },
    }

    try:
        response = httpx.post(url, headers=headers, json=payload, timeout=10.0)
        response.raise_for_status()
        logger.info(
            "Retrain webhook dispatched for {} drifted feature(s): {}",
            len(drifted_features),
            drifted_features,
        )
    except httpx.HTTPStatusError as exc:
        logger.error(
            "Retrain webhook failed: HTTP {} — {}", exc.response.status_code, exc.response.text
        )
    except httpx.RequestError as exc:
        logger.error("Retrain webhook request error: {}", exc)
