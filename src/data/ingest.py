"""Ingest and featurise Olist Brazilian E-Commerce data into a customer-level churn dataset."""
import sys
from pathlib import Path

import pandas as pd
import pandera as pa
from loguru import logger

OUTPUT_PATH = Path("data/raw/dataset.parquet")

TABLE_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
}

DATE_COLS = {
    "orders": [
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
}

_SCHEMA = pa.DataFrameSchema(
    {
        "total_orders": pa.Column(float, pa.Check.ge(1), nullable=False),
        "total_spend": pa.Column(float, pa.Check.ge(0), nullable=False),
        "avg_review_score": pa.Column(float, pa.Check.in_range(1.0, 5.0), nullable=False),
        "avg_delivery_delay_days": pa.Column(float, nullable=False),
        "unique_categories": pa.Column(float, pa.Check.ge(0), nullable=False),
        "cancel_rate": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "label": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
    },
    coerce=False,
)


def load_raw_tables(raw_dir: str) -> dict[str, pd.DataFrame]:
    """Load Olist CSV files from raw_dir; parse known date columns."""
    base = Path(raw_dir)
    tables: dict[str, pd.DataFrame] = {}
    for name, filename in TABLE_FILES.items():
        path = base / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Expected file not found: {path}. Run src/data/download.py first."
            )
        parse_dates = DATE_COLS.get(name, [])
        df = pd.read_csv(path, parse_dates=parse_dates if parse_dates else False)
        logger.info("Loaded {}: {} rows × {} cols", name, len(df), len(df.columns))
        tables[name] = df
    return tables


def build_customer_features(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join Olist tables and compute per-customer aggregations."""
    orders = tables["orders"]
    items = tables["order_items"]
    payments = tables["order_payments"]
    reviews = tables["order_reviews"]
    customers = tables["customers"]

    reference_date: pd.Timestamp = orders["order_purchase_timestamp"].max()
    logger.info("Reference date (max order timestamp): {}", reference_date.date())

    # --- days since last order ---
    last_order = (
        orders.groupby("customer_id")["order_purchase_timestamp"]
        .max()
        .rename("last_order_ts")
    )

    # --- total orders ---
    total_orders = (
        orders.groupby("customer_id")["order_id"]
        .nunique()
        .rename("total_orders")
    )

    # --- cancel rate ---
    canceled = (
        orders.assign(is_canceled=orders["order_status"].eq("canceled"))
        .groupby("customer_id")["is_canceled"]
        .mean()
        .rename("cancel_rate")
    )

    # --- delivery delay (positive = late) ---
    orders_with_delay = orders.dropna(
        subset=["order_delivered_customer_date", "order_estimated_delivery_date"]
    ).copy()
    orders_with_delay["delivery_delay_days"] = (
        orders_with_delay["order_delivered_customer_date"]
        - orders_with_delay["order_estimated_delivery_date"]
    ).dt.days

    delivery_delay = (
        orders_with_delay.groupby("customer_id")["delivery_delay_days"]
        .mean()
        .rename("avg_delivery_delay_days")
    )

    # --- total spend ---
    payment_per_order = payments.groupby("order_id")["payment_value"].sum().reset_index()
    order_customer = orders[["order_id", "customer_id"]].drop_duplicates()
    spend = (
        order_customer.merge(payment_per_order, on="order_id", how="left")
        .groupby("customer_id")["payment_value"]
        .sum()
        .rename("total_spend")
    )

    # --- avg review score ---
    review_per_order = reviews.groupby("order_id")["review_score"].mean().reset_index()
    global_mean_score: float = review_per_order["review_score"].mean()
    order_review = order_customer.merge(review_per_order, on="order_id", how="left")
    avg_review = (
        order_review.groupby("customer_id")["review_score"]
        .mean()
        .fillna(global_mean_score)
        .rename("avg_review_score")
    )

    # --- unique product categories ---
    items_with_order = items.merge(order_customer, on="order_id", how="left")
    # products table may be absent; handle gracefully
    if "products" in tables:
        products = tables["products"][["product_id", "product_category_name"]]
        items_with_order = items_with_order.merge(products, on="product_id", how="left")
        unique_categories = (
            items_with_order.groupby("customer_id")["product_category_name"]
            .nunique()
            .rename("unique_categories")
        )
    else:
        logger.warning("Products table missing — unique_categories set to 0")
        unique_categories = pd.Series(
            0, index=total_orders.index, name="unique_categories"
        )

    # --- assemble ---
    base = customers[["customer_id"]].drop_duplicates().set_index("customer_id")
    df = (
        base
        .join(last_order, how="left")
        .join(total_orders, how="left")
        .join(spend, how="left")
        .join(avg_review, how="left")
        .join(delivery_delay, how="left")
        .join(unique_categories, how="left")
        .join(canceled, how="left")
    )

    df["days_since_last_order"] = (
        reference_date - df["last_order_ts"]
    ).dt.days.astype(float)

    df = df.drop(columns=["last_order_ts"])
    df = df.dropna(subset=["days_since_last_order"])

    # Fill remaining nulls with sensible defaults
    df["avg_delivery_delay_days"] = df["avg_delivery_delay_days"].fillna(0.0)
    df["unique_categories"] = df["unique_categories"].fillna(0.0)
    df["cancel_rate"] = df["cancel_rate"].fillna(0.0)
    df["total_spend"] = df["total_spend"].fillna(0.0)
    df["avg_review_score"] = df["avg_review_score"].fillna(global_mean_score)

    df = df.reset_index()
    logger.info("Feature matrix: {} customers × {} features", len(df), len(df.columns) - 1)
    return df


def label_churn(df: pd.DataFrame, days_threshold: int = 90) -> pd.DataFrame:
    """Add churn label; drop days_since_last_order to prevent target leakage."""
    df = df.copy()
    df["label"] = (df["days_since_last_order"] > days_threshold).astype(int)
    df = df.drop(columns=["days_since_last_order"])

    churn_rate = df["label"].mean()
    logger.info(
        "Churn rate: {:.1f}% ({} churned / {} total) — threshold: {} days",
        churn_rate * 100,
        df["label"].sum(),
        len(df),
        days_threshold,
    )
    return df


def validate(df: pd.DataFrame) -> None:
    """Validate the labelled feature DataFrame against the fixed schema."""
    feature_df = df.drop(columns=["customer_id"], errors="ignore")
    try:
        _SCHEMA.validate(feature_df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        raise ValueError(
            f"Schema validation failed:\n{exc.failure_cases}"
        ) from exc
    logger.info("Pandera validation passed")


def save_data(df: pd.DataFrame, output_path: Path = OUTPUT_PATH) -> None:
    """Save the labelled DataFrame to Parquet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info("Saved {} rows → {}", len(df), output_path)


if __name__ == "__main__":
    raw_dir = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
    days_threshold = int(sys.argv[2]) if len(sys.argv) > 2 else 90

    tables = load_raw_tables(raw_dir)
    features = build_customer_features(tables)
    labelled = label_churn(features, days_threshold=days_threshold)
    validate(labelled)
    save_data(labelled)
