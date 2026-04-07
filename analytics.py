"""
analytics.py — RFM segmentation and Lifetime Value computation.
Reads customers_enriched.parquet (produced by etl.py) and saves:
    data/rfm.parquet

RFM Segments (Portuguese):
    Campeões        — R≥4, F≥4, M≥4
    Fiéis           — F≥3, M≥3 (and not Campeões)
    Em Risco        — R≤2, was active (F≥2)
    Prestes a Dormir— R≤2, F≤2
    Novos           — F=1
    Outros          — everyone else

Run:
    python analytics.py
"""

import os

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
RFM_PATH = os.path.join(DATA_DIR, "rfm.parquet")

# Expected lifetime in months by segment (used for LTV)
SEGMENT_LIFETIME = {
    "Campeões": 36,
    "Fiéis": 24,
    "Em Risco": 6,
    "Prestes a Dormir": 3,
    "Novos": 12,
    "Outros": 12,
}


# ---------------------------------------------------------------------------
# Core analytics
# ---------------------------------------------------------------------------

def compute_rfm(customers: pd.DataFrame) -> pd.DataFrame:
    """
    Compute R, F, M raw values and quintile scores (1-5) for each customer.
    Only customers with at least one order are scored; the rest get score=0.
    """
    print("  Calculando RFM...")

    active = customers[customers["total_orders"] > 0].copy()

    # Raw metrics (already in customers_enriched)
    active["recency"] = active["days_since_last_order"]
    active["frequency"] = active["total_orders"]
    active["monetary"] = active["total_revenue"]

    # Quintile scoring
    # Recency: lower days = better, so we invert the ranking
    active["r_score"] = pd.qcut(
        active["recency"].rank(method="first", ascending=False),
        q=5,
        labels=[1, 2, 3, 4, 5],
    ).astype(int)

    active["f_score"] = pd.qcut(
        active["frequency"].rank(method="first"),
        q=5,
        labels=[1, 2, 3, 4, 5],
    ).astype(int)

    active["m_score"] = pd.qcut(
        active["monetary"].rank(method="first"),
        q=5,
        labels=[1, 2, 3, 4, 5],
    ).astype(int)

    active["rfm_score"] = (
        active["r_score"].astype(str)
        + active["f_score"].astype(str)
        + active["m_score"].astype(str)
    )

    return active


def assign_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """Assign human-readable segments based on RFM scores."""
    print("  Atribuindo segmentos...")

    def segment(row: pd.Series) -> str:
        r, f, m = row["r_score"], row["f_score"], row["m_score"]
        if r >= 4 and f >= 4 and m >= 4:
            return "Campeões"
        if f >= 3 and m >= 3:
            return "Fiéis"
        if r <= 2 and f >= 2:
            return "Em Risco"
        if r <= 2 and f <= 2:
            return "Prestes a Dormir"
        if f == 1:
            return "Novos"
        return "Outros"

    rfm = rfm.copy()
    rfm["segment"] = rfm.apply(segment, axis=1)
    return rfm


def compute_ltv(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    LTV = avg_monthly_revenue * expected_lifetime_months
    avg_monthly_revenue = total_revenue / days_as_customer * 30
    """
    print("  Calculando LTV...")
    rfm = rfm.copy()

    # Avoid division by zero
    days_safe = rfm["days_as_customer"].replace(0, 1)
    rfm["avg_monthly_revenue"] = rfm["total_revenue"] / days_safe * 30

    rfm["expected_lifetime_months"] = rfm["segment"].map(SEGMENT_LIFETIME)
    rfm["ltv"] = rfm["avg_monthly_revenue"] * rfm["expected_lifetime_months"]

    return rfm


def run_analytics(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """Full analytics pipeline. Returns the RFM DataFrame."""
    customers_path = os.path.join(data_dir, "customers_enriched.parquet")
    if not os.path.exists(customers_path):
        raise FileNotFoundError(
            f"{customers_path} não encontrado. Execute 'python etl.py' primeiro."
        )

    customers = pd.read_parquet(customers_path)
    rfm = compute_rfm(customers)
    rfm = assign_segments(rfm)
    rfm = compute_ltv(rfm)

    os.makedirs(data_dir, exist_ok=True)
    rfm.to_parquet(os.path.join(data_dir, "rfm.parquet"), index=False)
    print(f"  Salvo: {os.path.join(data_dir, 'rfm.parquet')}")

    return rfm


def load_rfm(data_dir: str = DATA_DIR) -> pd.DataFrame:
    return pd.read_parquet(os.path.join(data_dir, "rfm.parquet"))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("ANALYTICS ENGINE — RFM + LTV")
    print("=" * 60)

    rfm = run_analytics()

    print("\n  Distribuição de segmentos:")
    seg_counts = rfm["segment"].value_counts()
    for seg, count in seg_counts.items():
        pct = count / len(rfm) * 100
        print(f"    {seg:<20} {count:>4} clientes ({pct:.1f}%)")

    print(f"\n  LTV médio por segmento:")
    ltv_by_seg = rfm.groupby("segment")["ltv"].mean().sort_values(ascending=False)
    for seg, ltv in ltv_by_seg.items():
        print(f"    {seg:<20} R$ {ltv:>10,.2f}")

    print("\nConcluído! Execute 'python models.py' para treinar os modelos.")
    print("=" * 60)


if __name__ == "__main__":
    main()
