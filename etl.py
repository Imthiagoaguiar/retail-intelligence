"""
etl.py — ETL pipeline for the Retail Intelligence System.
Reads raw data from data/retail.db, cleans it, computes derived fields,
and writes Parquet files to data/.

Outputs:
    data/customers_enriched.parquet
    data/orders_enriched.parquet
    data/monthly_revenue.parquet

Run:
    python etl.py
"""

import os
import sqlite3

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(__file__)
DB_PATH = os.path.join(BASE_DIR, "data", "retail.db")
DATA_DIR = os.path.join(BASE_DIR, "data")


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_raw(db_path: str = DB_PATH) -> dict[str, pd.DataFrame]:
    """Load all four raw tables from SQLite."""
    print(f"  Lendo banco de dados: {db_path}")
    conn = sqlite3.connect(db_path)
    tables = {}
    for table in ("customers", "products", "orders", "order_items"):
        tables[table] = pd.read_sql(f"SELECT * FROM {table}", conn)
    conn.close()
    print(
        f"    customers  : {len(tables['customers'])} linhas\n"
        f"    products   : {len(tables['products'])} linhas\n"
        f"    orders     : {len(tables['orders'])} linhas\n"
        f"    order_items: {len(tables['order_items'])} linhas"
    )
    return tables


# ---------------------------------------------------------------------------
# Transformations
# ---------------------------------------------------------------------------

def build_orders_enriched(
    orders: pd.DataFrame,
    items: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    """Add order_total, profit, margin_pct to orders."""
    print("  Construindo orders_enriched...")

    # item-level revenue & cost
    items = items.merge(
        products[["product_id", "cost_price"]], on="product_id", how="left"
    )
    items["item_revenue"] = items["unit_price"] * items["quantity"]
    items["item_cost"] = items["cost_price"] * items["quantity"]

    # aggregate to order level
    order_agg = (
        items.groupby("order_id")
        .agg(order_total=("item_revenue", "sum"), order_cost=("item_cost", "sum"))
        .reset_index()
    )

    orders = orders.copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"])

    orders_enriched = orders.merge(order_agg, on="order_id", how="left")
    orders_enriched["profit"] = orders_enriched["order_total"] - orders_enriched["order_cost"]
    orders_enriched["margin_pct"] = (
        orders_enriched["profit"] / orders_enriched["order_total"].replace(0, float("nan"))
    ) * 100

    # exclude cancelled orders from financial metrics (set to 0)
    mask_cancelled = orders_enriched["status"] == "cancelado"
    for col in ("order_total", "order_cost", "profit", "margin_pct"):
        orders_enriched.loc[mask_cancelled, col] = 0.0

    return orders_enriched


def build_customers_enriched(
    customers: pd.DataFrame,
    orders_enriched: pd.DataFrame,
) -> pd.DataFrame:
    """Add purchase aggregates to each customer."""
    print("  Construindo customers_enriched...")

    active_orders = orders_enriched[orders_enriched["status"] != "cancelado"].copy()

    today = pd.Timestamp("2025-01-01")  # reference date (day after data period)

    agg = (
        active_orders.groupby("customer_id")
        .agg(
            total_orders=("order_id", "count"),
            total_revenue=("order_total", "sum"),
            last_order_date=("order_date", "max"),
        )
        .reset_index()
    )
    agg["avg_order_value"] = agg["total_revenue"] / agg["total_orders"]
    agg["days_since_last_order"] = (today - agg["last_order_date"]).dt.days

    customers = customers.copy()
    customers["signup_date"] = pd.to_datetime(customers["signup_date"])

    customers_enriched = customers.merge(agg, on="customer_id", how="left")
    customers_enriched["total_orders"] = customers_enriched["total_orders"].fillna(0).astype(int)
    customers_enriched["total_revenue"] = customers_enriched["total_revenue"].fillna(0.0)
    customers_enriched["avg_order_value"] = customers_enriched["avg_order_value"].fillna(0.0)
    customers_enriched["days_since_last_order"] = customers_enriched[
        "days_since_last_order"
    ].fillna((today - customers_enriched["signup_date"]).dt.days)
    customers_enriched["days_as_customer"] = (
        today - customers_enriched["signup_date"]
    ).dt.days

    return customers_enriched


def build_monthly_revenue(
    orders_enriched: pd.DataFrame,
    customers: pd.DataFrame,
) -> pd.DataFrame:
    """Monthly aggregation of revenue, orders, new customers, avg ticket."""
    print("  Construindo monthly_revenue...")

    active = orders_enriched[orders_enriched["status"] != "cancelado"].copy()
    active["year_month"] = active["order_date"].dt.to_period("M")

    monthly = (
        active.groupby("year_month")
        .agg(
            revenue=("order_total", "sum"),
            orders=("order_id", "count"),
        )
        .reset_index()
    )
    monthly["avg_ticket"] = monthly["revenue"] / monthly["orders"]

    # new customers per month (based on signup_date)
    cust = customers.copy()
    cust["signup_date"] = pd.to_datetime(cust["signup_date"])
    cust["year_month"] = cust["signup_date"].dt.to_period("M")
    new_cust = cust.groupby("year_month").size().reset_index(name="new_customers")

    monthly = monthly.merge(new_cust, on="year_month", how="left")
    monthly["new_customers"] = monthly["new_customers"].fillna(0).astype(int)

    # keep only 2023-2024 range
    monthly = monthly[
        (monthly["year_month"] >= "2023-01") & (monthly["year_month"] <= "2024-12")
    ].copy()
    monthly = monthly.sort_values("year_month").reset_index(drop=True)
    monthly["year_month"] = monthly["year_month"].astype(str)

    return monthly


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def save_parquets(
    customers_enriched: pd.DataFrame,
    orders_enriched: pd.DataFrame,
    monthly_revenue: pd.DataFrame,
    data_dir: str = DATA_DIR,
) -> None:
    os.makedirs(data_dir, exist_ok=True)

    paths = {
        "customers_enriched": os.path.join(data_dir, "customers_enriched.parquet"),
        "orders_enriched": os.path.join(data_dir, "orders_enriched.parquet"),
        "monthly_revenue": os.path.join(data_dir, "monthly_revenue.parquet"),
    }

    customers_enriched.to_parquet(paths["customers_enriched"], index=False)
    orders_enriched.to_parquet(paths["orders_enriched"], index=False)
    monthly_revenue.to_parquet(paths["monthly_revenue"], index=False)

    for name, path in paths.items():
        size_kb = os.path.getsize(path) // 1024
        print(f"    {name}: {path}  ({size_kb} KB)")


# ---------------------------------------------------------------------------
# Public API (used by other modules)
# ---------------------------------------------------------------------------

def run_etl(db_path: str = DB_PATH, data_dir: str = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Run the full ETL and return the three enriched DataFrames."""
    tables = load_raw(db_path)
    orders_enriched = build_orders_enriched(
        tables["orders"], tables["order_items"], tables["products"]
    )
    customers_enriched = build_customers_enriched(tables["customers"], orders_enriched)
    monthly_revenue = build_monthly_revenue(orders_enriched, tables["customers"])
    save_parquets(customers_enriched, orders_enriched, monthly_revenue, data_dir)
    return {
        "customers_enriched": customers_enriched,
        "orders_enriched": orders_enriched,
        "monthly_revenue": monthly_revenue,
    }


def load_parquets(data_dir: str = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load already-processed Parquet files (faster than re-running ETL)."""
    return {
        "customers_enriched": pd.read_parquet(
            os.path.join(data_dir, "customers_enriched.parquet")
        ),
        "orders_enriched": pd.read_parquet(
            os.path.join(data_dir, "orders_enriched.parquet")
        ),
        "monthly_revenue": pd.read_parquet(
            os.path.join(data_dir, "monthly_revenue.parquet")
        ),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("ETL PIPELINE — RETAIL INTELLIGENCE")
    print("=" * 60)
    result = run_etl()
    print("\n  Resumo final:")
    for name, df in result.items():
        print(f"    {name}: {len(df)} linhas, {len(df.columns)} colunas")
    print("\nConcluído! Execute 'python analytics.py' para análise RFM.")
    print("=" * 60)


if __name__ == "__main__":
    main()
