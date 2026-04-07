"""
models.py — ML models for the Retail Intelligence System.

1. Sales Forecasting: LinearRegression on monthly revenue → next 3 months.
   Output: data/forecast.parquet

2. Churn Prediction: RandomForestClassifier on customer features.
   Churn definition: no purchase in the last 90 days (relative to 2025-01-01).
   Output: data/churn_predictions.parquet

Run:
    python models.py
"""

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")

REFERENCE_DATE = pd.Timestamp("2025-01-01")
CHURN_THRESHOLD_DAYS = 90


# ---------------------------------------------------------------------------
# 1. Sales Forecasting
# ---------------------------------------------------------------------------

def build_forecast_features(monthly: pd.DataFrame) -> pd.DataFrame:
    """Add time-based features for the regression model."""
    df = monthly.copy()
    df["period"] = pd.PeriodIndex(df["year_month"], freq="M")
    df = df.sort_values("period").reset_index(drop=True)

    # month_num: 1-based index from the start of the series
    df["month_num"] = np.arange(1, len(df) + 1)

    # Fourier terms for seasonality
    df["month_sin"] = np.sin(2 * np.pi * df["period"].dt.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["period"].dt.month / 12)

    # Q4 flag (Oct-Dec → Black Friday / Christmas boost)
    df["is_q4"] = (df["period"].dt.month >= 10).astype(int)

    return df


def train_sales_forecast(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """
    Train a LinearRegression on historical monthly revenue and produce a
    3-month ahead forecast (2025-01, 2025-02, 2025-03).
    Returns a DataFrame with columns: year_month, revenue, type (actual/forecast),
    lower_bound, upper_bound.
    """
    print("  [Previsão de Vendas] Carregando dados mensais...")
    monthly_path = os.path.join(data_dir, "monthly_revenue.parquet")
    if not os.path.exists(monthly_path):
        raise FileNotFoundError(
            f"{monthly_path} não encontrado. Execute 'python etl.py' primeiro."
        )

    monthly = pd.read_parquet(monthly_path)
    df = build_forecast_features(monthly)

    feature_cols = ["month_num", "month_sin", "month_cos", "is_q4"]
    X = df[feature_cols].values
    y = df["revenue"].values

    model = LinearRegression()
    model.fit(X, y)

    print(
        f"  [Previsão de Vendas] R² no conjunto de treino: "
        f"{model.score(X, y):.4f}"
    )

    # Build historical result rows
    df["predicted"] = model.predict(X)
    df["type"] = "actual"
    df["lower_bound"] = df["revenue"] * 0.85
    df["upper_bound"] = df["revenue"] * 1.15

    # Generate next 3 months
    last_period = df["period"].max()
    forecast_rows = []
    for i in range(1, 4):
        next_period = last_period + i
        month_num = df["month_num"].max() + i
        month_sin = np.sin(2 * np.pi * next_period.month / 12)
        month_cos = np.cos(2 * np.pi * next_period.month / 12)
        is_q4 = int(next_period.month >= 10)

        X_pred = np.array([[month_num, month_sin, month_cos, is_q4]])
        pred_revenue = float(model.predict(X_pred)[0])

        forecast_rows.append(
            {
                "year_month": str(next_period),
                "revenue": pred_revenue,
                "predicted": pred_revenue,
                "type": "forecast",
                "lower_bound": pred_revenue * 0.85,
                "upper_bound": pred_revenue * 1.15,
                "month_num": month_num,
                "month_sin": month_sin,
                "month_cos": month_cos,
                "is_q4": is_q4,
            }
        )

    forecast_df = pd.concat(
        [
            df[["year_month", "revenue", "predicted", "type", "lower_bound", "upper_bound"]],
            pd.DataFrame(forecast_rows)[
                ["year_month", "revenue", "predicted", "type", "lower_bound", "upper_bound"]
            ],
        ],
        ignore_index=True,
    )

    out_path = os.path.join(data_dir, "forecast.parquet")
    forecast_df.to_parquet(out_path, index=False)
    print(f"  [Previsão de Vendas] Salvo: {out_path}")

    return forecast_df


# ---------------------------------------------------------------------------
# 2. Churn Prediction
# ---------------------------------------------------------------------------

def prepare_churn_data(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """Build feature matrix for churn prediction."""
    customers_path = os.path.join(data_dir, "customers_enriched.parquet")
    if not os.path.exists(customers_path):
        raise FileNotFoundError(
            f"{customers_path} não encontrado. Execute 'python etl.py' primeiro."
        )

    customers = pd.read_parquet(customers_path)

    # Only customers with at least one order can have a churn label
    active = customers[customers["total_orders"] > 0].copy()

    # Churn = no purchase in the last 90 days
    active["churned"] = (active["days_since_last_order"] > CHURN_THRESHOLD_DAYS).astype(int)

    feature_cols = [
        "days_since_last_order",
        "total_orders",
        "avg_order_value",
        "days_as_customer",
    ]

    # Drop rows with NaN in features (shouldn't happen, but be safe)
    active = active.dropna(subset=feature_cols)

    return active, feature_cols


def train_churn_model(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """
    Train a RandomForestClassifier for churn prediction.
    Returns predictions DataFrame saved to data/churn_predictions.parquet.
    """
    print("  [Churn] Preparando dados...")
    customers, feature_cols = prepare_churn_data(data_dir)

    X = customers[feature_cols].values
    y = customers["churned"].values

    print(f"  [Churn] Clientes com churn: {y.sum()} / {len(y)} ({y.mean()*100:.1f}%)")

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, customers.index, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train_sc, y_train)

    y_pred = clf.predict(X_test_sc)
    y_prob = clf.predict_proba(X_test_sc)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    print(f"  [Churn] Acurácia no teste: {accuracy:.4f} ({accuracy*100:.1f}%)")
    print("  [Churn] Relatório de classificação:")
    report = classification_report(y_test, y_pred, target_names=["Ativo", "Churned"])
    for line in report.strip().split("\n"):
        print(f"    {line}")

    # Predict on all customers
    X_all_sc = scaler.transform(X)
    all_prob = clf.predict_proba(X_all_sc)[:, 1]
    all_pred = clf.predict(X_all_sc)

    result = customers[
        ["customer_id", "name", "days_since_last_order", "total_orders", "avg_order_value",
         "days_as_customer", "total_revenue", "churned"]
    ].copy()
    result["churn_probability"] = all_prob
    result["churn_predicted"] = all_pred
    result["risk_level"] = pd.cut(
        all_prob,
        bins=[0, 0.33, 0.66, 1.0],
        labels=["Baixo", "Médio", "Alto"],
        include_lowest=True,
    )

    out_path = os.path.join(data_dir, "churn_predictions.parquet")
    result.to_parquet(out_path, index=False)
    print(f"  [Churn] Salvo: {out_path}")

    return result


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------

def load_forecast(data_dir: str = DATA_DIR) -> pd.DataFrame:
    return pd.read_parquet(os.path.join(data_dir, "forecast.parquet"))


def load_churn(data_dir: str = DATA_DIR) -> pd.DataFrame:
    return pd.read_parquet(os.path.join(data_dir, "churn_predictions.parquet"))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("MODELOS DE ML — RETAIL INTELLIGENCE")
    print("=" * 60)

    print("\n[1/2] Previsão de Vendas")
    print("-" * 40)
    forecast = train_sales_forecast()
    forecast_rows = forecast[forecast["type"] == "forecast"]
    print("  Previsão para os próximos 3 meses:")
    for _, row in forecast_rows.iterrows():
        print(
            f"    {row['year_month']}  R$ {row['revenue']:>10,.2f}"
            f"  (±15%: R$ {row['lower_bound']:,.2f} – R$ {row['upper_bound']:,.2f})"
        )

    print("\n[2/2] Previsão de Churn")
    print("-" * 40)
    churn = train_churn_model()
    risk_summary = churn["risk_level"].value_counts()
    print("\n  Distribuição de risco:")
    for level in ["Alto", "Médio", "Baixo"]:
        count = risk_summary.get(level, 0)
        print(f"    {level:<8} {count:>4} clientes")

    print("\nConcluído! Execute 'streamlit run dashboard.py' para o dashboard.")
    print("=" * 60)


if __name__ == "__main__":
    main()
