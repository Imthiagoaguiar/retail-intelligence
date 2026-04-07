# Retail Intelligence — Pipeline de Inteligência de Varejo

Dashboard analítico com geração de dados sintéticos, análise RFM, previsão de vendas e simulação de cenários para tomada de decisão no varejo.

## Demonstração

![Dashboard Preview](https://placehold.co/800x400?text=Dashboard+Preview)

## Funcionalidades

- **Pipeline ETL** — ingestão de dados brutos (SQLite) e normalização em Parquet
- **Análise RFM** — segmentação automática de clientes em Campeões, Fiéis, Em Risco, Prestes a Dormir, Novos
- **LTV (Lifetime Value)** — estimativa do valor de longo prazo por cliente
- **Previsão de Vendas** — forecast para os próximos 3 meses com banda de confiança de ±15%
- **Modelo de Churn** — Random Forest para identificar clientes com risco de abandono
- **Simulador What-If** — teste cenários de preço, custo de aquisição e meta de novos clientes

## Arquitetura

```
retail-intelligence/
├── gerador.py        # Gerador de dados sintéticos com sazonalidade brasileira
├── etl.py            # Pipeline ETL: SQLite → Parquet
├── analytics.py      # Engine de analytics: RFM e LTV
├── models.py         # Modelos de ML: forecast e churn
├── dashboard.py      # Interface Streamlit (4 páginas)
├── requirements.txt
└── data/             # Gerado em runtime
    ├── retail.db
    ├── customers_enriched.parquet
    ├── orders_enriched.parquet
    ├── monthly_revenue.parquet
    ├── rfm.parquet
    ├── forecast.parquet
    └── churn_predictions.parquet
```

## Stack

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3.10+ |
| Dados | Pandas, NumPy, SQLite, Parquet |
| Machine Learning | Scikit-learn |
| Visualização | Plotly |
| Interface | Streamlit |

## Como Rodar

### 1. Clonar o repositório

```bash
git clone https://github.com/Imthiagoaguiar/retail-intelligence.git
cd retail-intelligence
```

### 2. Criar ambiente virtual e instalar dependências

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Executar o pipeline completo

```bash
python gerador.py    # Gera dados sintéticos (retail.db)
python etl.py        # Transforma e exporta para Parquet
python analytics.py  # Calcula RFM e LTV
python models.py     # Treina modelos e gera previsões
```

### 4. Iniciar o dashboard

```bash
streamlit run dashboard.py
```

Acesse em: `http://localhost:8501`

## Páginas do Dashboard

| Página | Descrição |
|---|---|
| Visão Geral | KPIs principais, receita mensal e receita por categoria |
| Análise de Clientes | Segmentos RFM, ranking de clientes e risco de churn |
| Previsão de Vendas | Histórico + projeção 3 meses com intervalo de confiança |
| Simulador What-If | Sliders interativos para simulação de cenários financeiros |

## Dados Sintéticos

Os dados são gerados com sazonalidade realista do varejo brasileiro:

- **Alta**: Novembro (Black Friday) e Dezembro (Natal)
- **Baixa**: Fevereiro e Março
- 500 clientes, 50 produtos em 5 categorias, ~5.000 pedidos em 24 meses

## Licença

MIT
