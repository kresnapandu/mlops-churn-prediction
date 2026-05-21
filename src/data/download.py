"""Download the Olist Brazilian E-Commerce dataset from Kaggle and profile it."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
from loguru import logger

RAW_DIR = Path("data/raw")

TABLES = [
    "olist_orders_dataset",
    "olist_order_items_dataset",
    "olist_order_payments_dataset",
    "olist_order_reviews_dataset",
    "olist_customers_dataset",
    "olist_products_dataset",
]

DATE_COLUMNS: dict[str, list[str]] = {
    "olist_orders_dataset": [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "olist_order_reviews_dataset": [
        "review_creation_date",
        "review_answer_timestamp",
    ],
}


def download(output_dir: Path = RAW_DIR) -> None:
    """Download and unzip the Olist dataset via the Kaggle CLI."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kaggle", "datasets", "download",
        "olistbr/brazilian-ecommerce",
        "-p", str(output_dir),
        "--unzip",
    ]
    logger.info("Running: {}", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error("Kaggle download failed:\n{}", result.stderr)
        sys.exit(1)
    logger.info("Download complete → {}", output_dir)


def load_tables(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load each Olist CSV into a DataFrame; parse known date columns."""
    frames: dict[str, pd.DataFrame] = {}
    for name in TABLES:
        path = raw_dir / f"{name}.csv"
        if not path.exists():
            logger.warning("File not found, skipping: {}", path)
            continue
        date_cols = DATE_COLUMNS.get(name, [])
        df = pd.read_csv(path, parse_dates=date_cols)
        frames[name] = df
        logger.info("{}: {} rows × {} cols", name, len(df), len(df.columns))
    return frames


def profile_nulls(frames: dict[str, pd.DataFrame]) -> None:
    """Log null counts for every column that has at least one missing value."""
    for name, df in frames.items():
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if missing.empty:
            logger.info("{}: no nulls", name)
        else:
            pct = (missing / len(df) * 100).round(2)
            report = "\n".join(
                f"  {col}: {cnt} ({pct[col]} %)" for col, cnt in missing.items()
            )
            logger.warning("{}: nulls found\n{}", name, report)


def profile_date_ranges(frames: dict[str, pd.DataFrame]) -> None:
    """Log min/max for every parsed datetime column."""
    for name, df in frames.items():
        date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        for col in date_cols:
            logger.info(
                "{}.{}: {} → {}",
                name, col,
                df[col].min().date() if not df[col].isna().all() else "NaT",
                df[col].max().date() if not df[col].isna().all() else "NaT",
            )


def profile_dtypes(frames: dict[str, pd.DataFrame]) -> None:
    """Log column names and dtypes for each table."""
    for name, df in frames.items():
        dtype_lines = "\n".join(
            f"  {col}: {dtype}" for col, dtype in df.dtypes.items()
        )
        logger.info("{} dtypes:\n{}", name, dtype_lines)


if __name__ == "__main__":
    download()
    frames = load_tables()
    profile_dtypes(frames)
    profile_nulls(frames)
    profile_date_ranges(frames)
