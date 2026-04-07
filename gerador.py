"""
gerador.py — Synthetic retail data generator.
Generates 500 customers, 50 products, ~5000 orders (2023-2024) with
realistic Brazilian retail seasonality and saves everything to
data/retail.db (SQLite).

Run:
    python gerador.py
"""

import os
import sqlite3
import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
N_CUSTOMERS = 500
N_PRODUCTS = 50
TARGET_ORDERS = 5000
DB_PATH = os.path.join(os.path.dirname(__file__), "data", "retail.db")

# Seasonality multipliers (index 0 = January)
SEASONALITY = {
    1: 0.80,
    2: 0.70,
    3: 0.75,
    4: 0.85,
    5: 0.90,
    6: 0.85,
    7: 0.90,
    8: 0.95,
    9: 1.00,
    10: 1.10,
    11: 1.50,
    12: 1.60,
}

CATEGORIES = ["Eletrônicos", "Roupas", "Casa", "Beleza", "Esportes"]

BRAZILIAN_FIRST_NAMES = [
    "Ana", "Bruno", "Carlos", "Daniela", "Eduardo", "Fernanda", "Gabriel",
    "Helena", "Igor", "Juliana", "Kaique", "Larissa", "Marcos", "Natalia",
    "Otávio", "Patrícia", "Rafael", "Sabrina", "Thiago", "Ursula",
    "Victor", "Wanda", "Xavier", "Yasmin", "Zeca", "Aline", "Beto",
    "Camila", "Diego", "Elisa", "Felipe", "Giovana", "Hugo", "Isabela",
    "João", "Kelly", "Leonardo", "Mariana", "Nicolas", "Olivia",
    "Paulo", "Quezia", "Ricardo", "Silvia", "Tiago", "Uriel",
    "Vanessa", "William", "Ximena", "Yago",
]

BRAZILIAN_LAST_NAMES = [
    "Silva", "Santos", "Oliveira", "Souza", "Rodrigues", "Ferreira",
    "Alves", "Pereira", "Lima", "Gomes", "Costa", "Ribeiro", "Martins",
    "Carvalho", "Almeida", "Lopes", "Sousa", "Fernandes", "Vieira",
    "Barbosa", "Rocha", "Dias", "Nascimento", "Andrade", "Moreira",
    "Nunes", "Marques", "Machado", "Mendes", "Freitas",
]

CITIES_STATES = [
    ("São Paulo", "SP"), ("Rio de Janeiro", "RJ"), ("Belo Horizonte", "MG"),
    ("Salvador", "BA"), ("Fortaleza", "CE"), ("Curitiba", "PR"),
    ("Manaus", "AM"), ("Recife", "PE"), ("Porto Alegre", "RS"),
    ("Belém", "PA"), ("Goiânia", "GO"), ("Guarulhos", "SP"),
    ("Campinas", "SP"), ("São Luís", "MA"), ("São Gonçalo", "RJ"),
    ("Maceió", "AL"), ("Natal", "RN"), ("Teresina", "PI"),
    ("Campo Grande", "MS"), ("João Pessoa", "PB"),
]

PRODUCT_NAMES = {
    "Eletrônicos": [
        "Smartphone Samsung Galaxy A54", "Notebook Dell Inspiron 15",
        "Fone de Ouvido Bluetooth JBL", "Smart TV 50\" LG 4K",
        "Tablet iPad 9ª Geração", "Carregador Wireless 15W",
        "Mouse sem Fio Logitech", "Teclado Mecânico Redragon",
        "Webcam Full HD 1080p", "SSD Externo 1TB Kingston",
    ],
    "Roupas": [
        "Camiseta Polo Lacoste", "Calça Jeans Levi's 511",
        "Tênis Nike Air Max 270", "Jaqueta Corta-Vento Adidas",
        "Vestido Floral Zara", "Moletom Básico Hering",
        "Bermuda Tactel Oakley", "Blusa de Frio Tommy Hilfiger",
        "Meia Kit 6 Pares Lupo", "Boné Aba Curva New Era",
    ],
    "Casa": [
        "Jogo de Cama Queen 300 Fios", "Panela de Pressão Elétrica Philips",
        "Aspirador de Pó Robô iRobot", "Liquidificador Mondial 1000W",
        "Cafeteira Expresso Nespresso", "Conjunto Talheres 24 Peças",
        "Toalha de Banho Karsten", "Tapete Persa 2x3m",
        "Luminária de Mesa LED", "Porta-retratos Digital 10\"",
    ],
    "Beleza": [
        "Perfume Carolina Herrera 212", "Kit Skincare Neutrogena",
        "Shampoo Kerastase 250ml", "Batom Líquido MAC",
        "Protetor Solar FPS 50 La Roche-Posay", "Sérum Vitamina C The Ordinary",
        "Escova Rotativa Philips", "Kit Manicure Completo",
        "Creme Hidratante Nivea 400ml", "Paleta de Sombras Urban Decay",
    ],
    "Esportes": [
        "Bicicleta Speed Trek 700c", "Esteira Elétrica Movement",
        "Kit Halteres Emborrachados 20kg", "Bola de Futebol Nike Premier",
        "Raquete de Tênis Wilson", "Bermuda de Natação Speedo",
        "Luva de Box Everlast", "Tênis de Corrida Asics Gel",
        "Mochila Esportiva Oakley 32L", "Garrafa Térmica Stanley 1L",
    ],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def random_date(start: date, end: date, rng: np.random.Generator) -> date:
    delta = (end - start).days
    return start + timedelta(days=int(rng.integers(0, delta + 1)))


def weighted_random_date(year: int, rng: np.random.Generator) -> date:
    """Pick a random date within *year* using monthly seasonality weights."""
    months = list(SEASONALITY.keys())
    weights = list(SEASONALITY.values())
    weights_arr = np.array(weights, dtype=float)
    weights_arr /= weights_arr.sum()

    month = rng.choice(months, p=weights_arr)
    # pick a random day within that month
    start = date(year, month, 1)
    if month == 12:
        end = date(year, 12, 31)
    else:
        end = date(year, month + 1, 1) - timedelta(days=1)
    return random_date(start, end, rng)


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

def generate_customers(n: int, rng: np.random.Generator) -> pd.DataFrame:
    print(f"  Gerando {n} clientes...")
    rows = []
    start = date(2022, 1, 1)
    end = date(2023, 6, 30)
    for i in range(1, n + 1):
        first = rng.choice(BRAZILIAN_FIRST_NAMES)
        last = rng.choice(BRAZILIAN_LAST_NAMES)
        city, state = CITIES_STATES[int(rng.integers(0, len(CITIES_STATES)))]
        signup = random_date(start, end, rng)
        acq_cost = round(float(rng.uniform(20, 150)), 2)
        rows.append(
            {
                "customer_id": i,
                "name": f"{first} {last}",
                "city": city,
                "state": state,
                "signup_date": signup.isoformat(),
                "acquisition_cost": acq_cost,
            }
        )
    return pd.DataFrame(rows)


def generate_products(rng: np.random.Generator) -> pd.DataFrame:
    print(f"  Gerando {N_PRODUCTS} produtos...")
    rows = []
    pid = 1
    for category, names in PRODUCT_NAMES.items():
        for name in names:
            cost = round(float(rng.uniform(20, 800)), 2)
            # margin between 20% and 60%
            margin = rng.uniform(1.20, 1.60)
            sell = round(cost * margin, 2)
            rows.append(
                {
                    "product_id": pid,
                    "name": name,
                    "category": category,
                    "cost_price": cost,
                    "sell_price": sell,
                }
            )
            pid += 1
    return pd.DataFrame(rows)


def generate_orders_and_items(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    target: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print(f"  Gerando ~{target} pedidos e itens...")
    customer_ids = customers["customer_id"].tolist()
    product_ids = products["product_id"].tolist()
    sell_prices = dict(zip(products["product_id"], products["sell_price"]))

    orders = []
    items = []
    order_id = 1
    item_id = 1

    years = [2023, 2024]
    # distribute orders proportionally across years weighted by total seasonality
    total_weight = sum(SEASONALITY.values()) * 2  # same weight both years
    orders_per_year = {y: target // len(years) for y in years}
    orders_per_year[2024] += target - sum(orders_per_year.values())

    statuses = ["entregue", "entregue", "entregue", "cancelado", "entregue"]

    for year in years:
        for _ in range(orders_per_year[year]):
            order_date = weighted_random_date(year, rng)
            cid = int(rng.choice(customer_ids))
            status = statuses[int(rng.integers(0, len(statuses)))]
            n_items = int(rng.integers(1, 6))  # 1-5 items

            orders.append(
                {
                    "order_id": order_id,
                    "customer_id": cid,
                    "order_date": order_date.isoformat(),
                    "status": status,
                }
            )

            chosen_products = rng.choice(product_ids, size=n_items, replace=False)
            for pid in chosen_products:
                qty = int(rng.integers(1, 4))
                unit_price = sell_prices[pid]
                items.append(
                    {
                        "item_id": item_id,
                        "order_id": order_id,
                        "product_id": int(pid),
                        "quantity": qty,
                        "unit_price": unit_price,
                    }
                )
                item_id += 1

            order_id += 1

    return pd.DataFrame(orders), pd.DataFrame(items)


# ---------------------------------------------------------------------------
# Database writer
# ---------------------------------------------------------------------------

def save_to_sqlite(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    orders: pd.DataFrame,
    items: pd.DataFrame,
    db_path: str,
) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    print(f"  Salvando em {db_path}...")

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.executescript(
        """
        DROP TABLE IF EXISTS order_items;
        DROP TABLE IF EXISTS orders;
        DROP TABLE IF EXISTS products;
        DROP TABLE IF EXISTS customers;

        CREATE TABLE customers (
            customer_id      INTEGER PRIMARY KEY,
            name             TEXT NOT NULL,
            city             TEXT NOT NULL,
            state            TEXT NOT NULL,
            signup_date      TEXT NOT NULL,
            acquisition_cost REAL NOT NULL
        );

        CREATE TABLE products (
            product_id  INTEGER PRIMARY KEY,
            name        TEXT NOT NULL,
            category    TEXT NOT NULL,
            cost_price  REAL NOT NULL,
            sell_price  REAL NOT NULL
        );

        CREATE TABLE orders (
            order_id    INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
            order_date  TEXT NOT NULL,
            status      TEXT NOT NULL
        );

        CREATE TABLE order_items (
            item_id    INTEGER PRIMARY KEY,
            order_id   INTEGER NOT NULL REFERENCES orders(order_id),
            product_id INTEGER NOT NULL REFERENCES products(product_id),
            quantity   INTEGER NOT NULL,
            unit_price REAL NOT NULL
        );
        """
    )
    conn.commit()

    customers.to_sql("customers", conn, if_exists="append", index=False)
    products.to_sql("products", conn, if_exists="append", index=False)
    orders.to_sql("orders", conn, if_exists="append", index=False)
    items.to_sql("order_items", conn, if_exists="append", index=False)

    conn.close()
    print("  Banco de dados criado com sucesso.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("GERADOR DE DADOS SINTÉTICOS — RETAIL INTELLIGENCE")
    print("=" * 60)

    rng = np.random.default_rng(RANDOM_SEED)
    random.seed(RANDOM_SEED)

    customers = generate_customers(N_CUSTOMERS, rng)
    products = generate_products(rng)
    orders, items = generate_orders_and_items(customers, products, TARGET_ORDERS, rng)

    print(
        f"\n  Resumo:\n"
        f"    Clientes  : {len(customers)}\n"
        f"    Produtos  : {len(products)}\n"
        f"    Pedidos   : {len(orders)}\n"
        f"    Itens     : {len(items)}\n"
    )

    save_to_sqlite(customers, products, orders, items, DB_PATH)
    print("\nConcluído! Execute 'python etl.py' para processar os dados.")
    print("=" * 60)


if __name__ == "__main__":
    main()
