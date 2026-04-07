"""
dashboard.py — Streamlit dashboard for the Retail Intelligence System.

Pages:
    1. Visão Geral        — KPIs + revenue charts
    2. Análise de Clientes — RFM segments + top customers + churn risk
    3. Previsão de Vendas  — Historical revenue + 3-month forecast
    4. Simulador What-If   — Price / CAC / new-customer sliders

Run:
    streamlit run dashboard.py
"""

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Retail Intelligence",
    layout="wide",
    page_icon="🛒",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    [data-testid="metric-container"] {
        background-color: #1e2130;
        border: 1px solid #2e3250;
        border-radius: 8px;
        padding: 16px 20px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Data loaders (cached)
# ---------------------------------------------------------------------------


@st.cache_data(ttl=300)
def load_data() -> dict[str, pd.DataFrame]:
    """Load all pre-processed Parquet files."""
    required = [
        "customers_enriched.parquet",
        "orders_enriched.parquet",
        "monthly_revenue.parquet",
        "rfm.parquet",
        "forecast.parquet",
        "churn_predictions.parquet",
    ]
    missing = [f for f in required if not os.path.exists(os.path.join(DATA_DIR, f))]
    if missing:
        st.error(
            f"Arquivos não encontrados: {missing}\n\n"
            "Execute os scripts na ordem:\n"
            "1. `python gerador.py`\n"
            "2. `python etl.py`\n"
            "3. `python analytics.py`\n"
            "4. `python models.py`"
        )
        st.stop()

    return {
        "customers": pd.read_parquet(os.path.join(DATA_DIR, "customers_enriched.parquet")),
        "orders": pd.read_parquet(os.path.join(DATA_DIR, "orders_enriched.parquet")),
        "monthly": pd.read_parquet(os.path.join(DATA_DIR, "monthly_revenue.parquet")),
        "rfm": pd.read_parquet(os.path.join(DATA_DIR, "rfm.parquet")),
        "forecast": pd.read_parquet(os.path.join(DATA_DIR, "forecast.parquet")),
        "churn": pd.read_parquet(os.path.join(DATA_DIR, "churn_predictions.parquet")),
    }


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
SEGMENT_COLORS = {
    "Campeões": "#00CC96",
    "Fiéis": "#636EFA",
    "Em Risco": "#EF553B",
    "Prestes a Dormir": "#FFA15A",
    "Novos": "#19D3F3",
    "Outros": "#B6E880",
}


# ---------------------------------------------------------------------------
# Page 1 — Visão Geral
# ---------------------------------------------------------------------------

def page_visao_geral(data: dict[str, pd.DataFrame]) -> None:
    st.title("📊 Visão Geral")
    st.markdown("---")

    orders = data["orders"]
    customers = data["customers"]
    monthly = data["monthly"]

    active_orders = orders[orders["status"] != "cancelado"]

    total_revenue = active_orders["order_total"].sum()
    total_orders = len(active_orders)
    avg_ticket = total_revenue / total_orders if total_orders else 0
    active_customers = customers[customers["total_orders"] > 0].shape[0]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("💰 Receita Total", f"R$ {total_revenue:,.0f}")
    with col2:
        st.metric("🛒 Total de Pedidos", f"{total_orders:,}")
    with col3:
        st.metric("🎫 Ticket Médio", f"R$ {avg_ticket:,.2f}")
    with col4:
        st.metric("👥 Clientes Ativos", f"{active_customers:,}")

    st.markdown("---")

    # Revenue by month bar chart
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("Receita Mensal")
        fig_bar = px.bar(
            monthly,
            x="year_month",
            y="revenue",
            color_discrete_sequence=["#636EFA"],
            labels={"year_month": "Mês", "revenue": "Receita (R$)"},
            text_auto=".2s",
        )
        fig_bar.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis_tickangle=-45,
            showlegend=False,
        )
        fig_bar.update_traces(textposition="outside")
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.subheader("Receita por Categoria")

        # Get category from products join
        orders_enriched = data["orders"]
        orders_db_path = os.path.join(DATA_DIR, "..", "data", "retail.db")

        # Reconstruct category revenue from order_items via orders_enriched
        # We'll use product category data embedded in order items
        import sqlite3

        try:
            db_path = os.path.join(DATA_DIR, "retail.db")
            conn = sqlite3.connect(db_path)
            cat_query = """
                SELECT p.category,
                       SUM(oi.quantity * oi.unit_price) AS revenue
                FROM order_items oi
                JOIN products p ON oi.product_id = p.product_id
                JOIN orders o ON oi.order_id = o.order_id
                WHERE o.status != 'cancelado'
                GROUP BY p.category
            """
            cat_df = pd.read_sql(cat_query, conn)
            conn.close()

            fig_pie = px.pie(
                cat_df,
                values="revenue",
                names="category",
                hole=0.4,
                color_discrete_sequence=px.colors.qualitative.Plotly,
            )
            fig_pie.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        except Exception as e:
            st.warning(f"Não foi possível carregar categorias: {e}")

    # Monthly trend table
    st.subheader("Resumo Mensal")
    display_monthly = monthly.copy()
    display_monthly["revenue"] = display_monthly["revenue"].map("R$ {:,.2f}".format)
    display_monthly["avg_ticket"] = display_monthly["avg_ticket"].map("R$ {:,.2f}".format)
    display_monthly.columns = ["Mês", "Receita", "Pedidos", "Ticket Médio", "Novos Clientes"]
    st.dataframe(display_monthly, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page 2 — Análise de Clientes
# ---------------------------------------------------------------------------

def page_clientes(data: dict[str, pd.DataFrame]) -> None:
    st.title("👥 Análise de Clientes (RFM)")
    st.markdown("---")

    rfm = data["rfm"]
    churn = data["churn"]

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Distribuição de Segmentos")
        seg_counts = rfm["segment"].value_counts().reset_index()
        seg_counts.columns = ["Segmento", "Clientes"]
        colors = [SEGMENT_COLORS.get(s, "#888") for s in seg_counts["Segmento"]]

        fig_seg = px.pie(
            seg_counts,
            values="Clientes",
            names="Segmento",
            hole=0.45,
            color="Segmento",
            color_discrete_map=SEGMENT_COLORS,
        )
        fig_seg.update_traces(textposition="inside", textinfo="percent+label")
        fig_seg.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=True,
        )
        st.plotly_chart(fig_seg, use_container_width=True)

    with col_right:
        st.subheader("Clientes em Risco de Churn")
        risk_counts = churn["risk_level"].value_counts().reindex(
            ["Alto", "Médio", "Baixo"], fill_value=0
        ).reset_index()
        risk_counts.columns = ["Risco", "Clientes"]

        risk_colors = {"Alto": "#EF553B", "Médio": "#FFA15A", "Baixo": "#00CC96"}
        color_list = [risk_colors[r] for r in risk_counts["Risco"]]

        fig_risk = px.bar(
            risk_counts,
            x="Risco",
            y="Clientes",
            color="Risco",
            color_discrete_map=risk_colors,
            text="Clientes",
        )
        fig_risk.update_traces(textposition="outside")
        fig_risk.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    st.markdown("---")
    st.subheader("Top 20 Clientes por Receita")

    top20 = (
        rfm.nlargest(20, "monetary")[
            ["name", "city", "state", "segment", "frequency", "monetary", "ltv",
             "r_score", "f_score", "m_score"]
        ]
        .copy()
    )
    top20["monetary"] = top20["monetary"].map("R$ {:,.2f}".format)
    top20["ltv"] = top20["ltv"].map("R$ {:,.2f}".format)
    top20.columns = [
        "Nome", "Cidade", "Estado", "Segmento", "Pedidos",
        "Receita Total", "LTV Estimado", "R", "F", "M",
    ]
    st.dataframe(top20, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Estatísticas RFM por Segmento")
    seg_stats = (
        rfm.groupby("segment")
        .agg(
            Clientes=("customer_id", "count"),
            Recência_Média=("recency", "mean"),
            Frequência_Média=("frequency", "mean"),
            Receita_Média=("monetary", "mean"),
            LTV_Médio=("ltv", "mean"),
        )
        .reset_index()
        .rename(columns={"segment": "Segmento"})
    )
    seg_stats["Recência_Média"] = seg_stats["Recência_Média"].map("{:.0f} dias".format)
    seg_stats["Frequência_Média"] = seg_stats["Frequência_Média"].map("{:.1f}".format)
    seg_stats["Receita_Média"] = seg_stats["Receita_Média"].map("R$ {:,.2f}".format)
    seg_stats["LTV_Médio"] = seg_stats["LTV_Médio"].map("R$ {:,.2f}".format)
    st.dataframe(seg_stats, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page 3 — Previsão de Vendas
# ---------------------------------------------------------------------------

def page_forecast(data: dict[str, pd.DataFrame]) -> None:
    st.title("📈 Previsão de Vendas")
    st.markdown("---")

    forecast = data["forecast"]

    actual = forecast[forecast["type"] == "actual"].copy()
    predicted = forecast[forecast["type"] == "forecast"].copy()

    fig = go.Figure()

    # Historical revenue
    fig.add_trace(
        go.Scatter(
            x=actual["year_month"],
            y=actual["revenue"],
            mode="lines+markers",
            name="Receita Histórica",
            line=dict(color="#636EFA", width=2),
            marker=dict(size=6),
        )
    )

    # Forecast line
    # Connect last actual point to first forecast for visual continuity
    last_actual = actual.iloc[-1]
    first_forecast = predicted.iloc[0]
    bridge_x = [last_actual["year_month"], first_forecast["year_month"]]
    bridge_y = [last_actual["revenue"], first_forecast["revenue"]]

    fig.add_trace(
        go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines",
            line=dict(color="#EF553B", width=2, dash="dash"),
            showlegend=False,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=predicted["year_month"],
            y=predicted["revenue"],
            mode="lines+markers",
            name="Previsão (próx. 3 meses)",
            line=dict(color="#EF553B", width=2, dash="dash"),
            marker=dict(size=8, symbol="diamond"),
        )
    )

    # Confidence band (±15%)
    fig.add_trace(
        go.Scatter(
            x=list(predicted["year_month"]) + list(reversed(list(predicted["year_month"]))),
            y=list(predicted["upper_bound"]) + list(reversed(list(predicted["lower_bound"]))),
            fill="toself",
            fillcolor="rgba(239, 85, 59, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Intervalo ±15%",
            showlegend=True,
        )
    )

    fig.update_layout(
        title="Receita Mensal — Histórico e Previsão",
        xaxis_title="Mês",
        yaxis_title="Receita (R$)",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis_tickangle=-45,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Detalhes da Previsão")

    col1, col2, col3 = st.columns(3)
    for i, (_, row) in enumerate(predicted.iterrows()):
        cols = [col1, col2, col3]
        with cols[i]:
            st.metric(
                label=f"📅 {row['year_month']}",
                value=f"R$ {row['revenue']:,.0f}",
                help=f"Intervalo: R$ {row['lower_bound']:,.0f} – R$ {row['upper_bound']:,.0f}",
            )

    with st.expander("ℹ️ Sobre o modelo"):
        st.markdown(
            """
            **Modelo**: Regressão Linear com features temporais:
            - `month_num`: índice sequencial do mês
            - `month_sin` / `month_cos`: sazonalidade anual via termos de Fourier
            - `is_q4`: flag para outubro-dezembro (Black Friday / Natal)

            O intervalo de confiança representa ±15% em torno da previsão central.
            """
        )


# ---------------------------------------------------------------------------
# Page 4 — Simulador What-If
# ---------------------------------------------------------------------------

def page_simulador(data: dict[str, pd.DataFrame]) -> None:
    st.title("🔮 Simulador What-If")
    st.markdown(
        "Ajuste os parâmetros abaixo para simular cenários e ver o impacto na receita e lucro."
    )
    st.markdown("---")

    orders = data["orders"]
    customers = data["customers"]
    forecast = data["forecast"]

    active_orders = orders[orders["status"] != "cancelado"]
    current_revenue = active_orders["order_total"].sum()
    current_profit = active_orders["profit"].sum()
    current_margin = (current_profit / current_revenue * 100) if current_revenue else 0

    avg_order_value = current_revenue / len(active_orders) if len(active_orders) else 0
    avg_cac = customers["acquisition_cost"].mean()

    # Sidebar sliders
    st.sidebar.markdown("---")
    st.sidebar.subheader("🎛️ Parâmetros do Simulador")

    price_change = st.sidebar.slider(
        "Variação de Preço (%)",
        min_value=-20,
        max_value=20,
        value=0,
        step=1,
        help="Quanto os preços de venda variam em relação ao cenário atual",
    )
    cac_change = st.sidebar.slider(
        "Variação no Custo de Aquisição (%)",
        min_value=-30,
        max_value=30,
        value=0,
        step=1,
        help="Variação percentual no CAC (Custo de Aquisição de Cliente)",
    )
    new_customers = st.sidebar.slider(
        "Meta de Novos Clientes",
        min_value=0,
        max_value=200,
        value=0,
        step=10,
        help="Quantos novos clientes adquirir no próximo período",
    )

    # Simulation logic
    price_multiplier = 1 + price_change / 100
    cac_multiplier = 1 + cac_change / 100

    # Revenue impact: price change scales revenue and affects margins
    # Cost of goods stays the same, so margin improves with price increases
    sim_revenue = current_revenue * price_multiplier
    # New customers contribute avg_order_value * some orders (assume ~3 orders/year for new)
    new_customer_revenue = new_customers * avg_order_value * 3
    sim_total_revenue = sim_revenue + new_customer_revenue

    # Profit: apply price change to margins (cost stays fixed)
    sim_profit = current_profit * price_multiplier
    # New customer acquisition cost
    sim_cac_total = new_customers * avg_cac * cac_multiplier
    sim_profit += new_customer_revenue * (current_margin / 100)
    sim_profit -= sim_cac_total

    sim_margin = (sim_profit / sim_total_revenue * 100) if sim_total_revenue else 0

    # Revenue delta
    rev_delta = sim_total_revenue - current_revenue
    profit_delta = sim_profit - current_profit

    # KPI row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "📈 Receita Projetada",
            f"R$ {sim_total_revenue:,.0f}",
            delta=f"R$ {rev_delta:+,.0f}",
        )
    with col2:
        st.metric(
            "💵 Lucro Projetado",
            f"R$ {sim_profit:,.0f}",
            delta=f"R$ {profit_delta:+,.0f}",
        )
    with col3:
        st.metric(
            "📊 Margem Projetada",
            f"{sim_margin:.1f}%",
            delta=f"{sim_margin - current_margin:+.1f}%",
        )

    st.markdown("---")

    # Comparison bar chart
    st.subheader("Cenário Atual vs. Simulado")

    comparison_df = pd.DataFrame(
        {
            "Cenário": ["Cenário Atual", "Cenário Simulado"],
            "Receita": [current_revenue, sim_total_revenue],
            "Lucro": [current_profit, sim_profit],
        }
    )

    comparison_long = comparison_df.melt(
        id_vars="Cenário", var_name="Métrica", value_name="Valor (R$)"
    )

    fig_comp = px.bar(
        comparison_long,
        x="Métrica",
        y="Valor (R$)",
        color="Cenário",
        barmode="group",
        color_discrete_sequence=["#636EFA", "#EF553B"],
        text_auto=".2s",
    )
    fig_comp.update_traces(textposition="outside")
    fig_comp.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    st.markdown("---")
    st.subheader("Premissas do Simulador")

    assumptions = {
        "Receita atual (base)": f"R$ {current_revenue:,.2f}",
        "Lucro atual (base)": f"R$ {current_profit:,.2f}",
        "Margem atual": f"{current_margin:.1f}%",
        "Ticket médio": f"R$ {avg_order_value:,.2f}",
        "CAC médio atual": f"R$ {avg_cac:,.2f}",
        "CAC simulado": f"R$ {avg_cac * cac_multiplier:,.2f}",
        "Receita de novos clientes": f"R$ {new_customer_revenue:,.2f}",
        "Custo de aquisição total": f"R$ {sim_cac_total:,.2f}",
    }
    for k, v in assumptions.items():
        st.markdown(f"- **{k}**: {v}")


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

def main() -> None:
    data = load_data()

    st.sidebar.image(
        "https://img.icons8.com/fluency/96/shop.png",
        width=64,
    )
    st.sidebar.title("Retail Intelligence")
    st.sidebar.markdown("Sistema de Inteligência de Varejo")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navegação",
        [
            "📊 Visão Geral",
            "👥 Análise de Clientes",
            "📈 Previsão de Vendas",
            "🔮 Simulador What-If",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Dados: 2023-2024 | {len(data['customers'])} clientes | "
        f"{len(data['orders'])} pedidos"
    )

    if page == "📊 Visão Geral":
        page_visao_geral(data)
    elif page == "👥 Análise de Clientes":
        page_clientes(data)
    elif page == "📈 Previsão de Vendas":
        page_forecast(data)
    elif page == "🔮 Simulador What-If":
        page_simulador(data)


if __name__ == "__main__":
    main()
