"""Synthetic retail inventory: 36 SKUs, 2 warehouses, 6 suppliers, 120 days of sales.

Demand is not typed in by hand: it is estimated from the daily sales history,
which has weekly seasonality and noise, so the reorder logic has to deal with
variability the way a real planner does. Everything comes from a fixed seed.
"""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np

HISTORY_DAYS = 120
AS_OF = date(2026, 11, 30)          # "today" for the dataset
WAREHOUSES = ["PUN-01", "BOM-02"]

SUPPLIERS = [
    # id, name, mean lead time (days), lead time std (days)
    ("SUP-A", "Northwind Personal Care", 4, 1.0),
    ("SUP-B", "Blue Harbour Household", 6, 1.5),
    ("SUP-C", "Green Valley Dairy", 2, 0.5),
    ("SUP-D", "Sunrise Bakery Co", 1, 0.3),
    ("SUP-E", "Coastal Beverages", 5, 2.0),
    ("SUP-F", "Metro Grooming Supplies", 7, 2.5),
]

# sku, name, category, supplier, unit cost, base daily demand (per warehouse)
PRODUCTS = [
    ("PC-101", "Toothpaste Mint 100g", "personal_care", "SUP-A", 1.10, 9.0),
    ("PC-102", "Toothpaste Whitening 100g", "personal_care", "SUP-A", 1.60, 4.0),
    ("PC-103", "Toothbrush Soft", "personal_care", "SUP-A", 0.80, 3.0),
    ("PC-104", "Mouthwash 500ml", "personal_care", "SUP-A", 2.40, 1.5),
    ("PC-105", "Dental Floss", "personal_care", "SUP-A", 0.90, 1.2),
    ("PC-106", "Shampoo Anti-Dandruff 400ml", "personal_care", "SUP-A", 3.10, 3.5),
    ("PC-107", "Shampoo Herbal 400ml", "personal_care", "SUP-A", 2.70, 2.5),
    ("PC-108", "Conditioner 400ml", "personal_care", "SUP-A", 2.90, 1.8),
    ("PC-109", "Bath Soap 4-pack", "personal_care", "SUP-A", 1.90, 8.0),
    ("PC-110", "Hand Wash Refill 750ml", "personal_care", "SUP-A", 2.20, 3.0),
    ("GR-201", "Razor 3-Blade", "grooming", "SUP-F", 3.50, 0.8),
    ("GR-202", "Razor Cartridges 4-pack", "grooming", "SUP-F", 6.20, 1.1),
    ("GR-203", "Shaving Cream 70g", "grooming", "SUP-F", 1.40, 1.3),
    ("GR-204", "Shaving Gel 200ml", "grooming", "SUP-F", 2.60, 0.9),
    ("GR-205", "Shaving Foam 300ml", "grooming", "SUP-F", 2.30, 1.0),
    ("GR-206", "Aftershave Balm", "grooming", "SUP-F", 4.10, 0.4),
    ("HH-301", "Laundry Detergent 2kg", "household", "SUP-B", 5.80, 4.5),
    ("HH-302", "Dishwash Liquid 750ml", "household", "SUP-B", 1.70, 5.0),
    ("HH-303", "Toilet Paper 12-roll", "household", "SUP-B", 4.20, 11.0),
    ("HH-304", "Kitchen Towels 4-roll", "household", "SUP-B", 2.10, 4.0),
    ("HH-305", "Floor Cleaner 1L", "household", "SUP-B", 2.50, 2.2),
    ("HH-306", "Garbage Bags Large", "household", "SUP-B", 1.80, 2.8),
    ("DY-401", "Milk Toned 1L", "dairy", "SUP-C", 0.70, 28.0),
    ("DY-402", "Eggs 12-pack", "dairy", "SUP-C", 1.50, 9.0),
    ("DY-403", "Cheese Slices 200g", "dairy", "SUP-C", 2.20, 3.2),
    ("DY-404", "Butter 500g", "dairy", "SUP-C", 3.40, 2.6),
    ("DY-405", "Greek Yogurt 400g", "dairy", "SUP-C", 1.90, 4.4),
    ("DY-406", "Paneer 200g", "dairy", "SUP-C", 1.60, 5.5),
    ("BK-501", "Whole Wheat Bread", "bakery", "SUP-D", 0.90, 14.0),
    ("BK-502", "Multigrain Bread", "bakery", "SUP-D", 1.20, 6.0),
    ("BK-503", "Burger Buns 6-pack", "bakery", "SUP-D", 1.00, 3.5),
    ("BV-601", "Orange Juice 1L", "beverages", "SUP-E", 1.80, 5.0),
    ("BV-602", "Apple Juice 1L", "beverages", "SUP-E", 1.80, 3.6),
    ("BV-603", "Green Tea 100 bags", "beverages", "SUP-E", 3.20, 1.7),
    ("BV-604", "Ground Coffee 250g", "beverages", "SUP-E", 4.60, 2.1),
    ("BV-605", "Sparkling Water 6-pack", "beverages", "SUP-E", 2.40, 4.2),
]

SCHEMA = """
CREATE TABLE suppliers (supplier_id TEXT PRIMARY KEY, name TEXT, lead_time_mean REAL, lead_time_std REAL);
CREATE TABLE products (sku TEXT PRIMARY KEY, name TEXT, category TEXT,
                       supplier_id TEXT REFERENCES suppliers(supplier_id), unit_cost REAL);
CREATE TABLE stock (sku TEXT REFERENCES products(sku), warehouse TEXT,
                    on_hand INTEGER, on_order INTEGER, PRIMARY KEY (sku, warehouse));
CREATE TABLE sales_daily (sku TEXT, warehouse TEXT, day TEXT, units INTEGER,
                          PRIMARY KEY (sku, warehouse, day));
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
"""


def build_database(path: str | Path, seed: int = 11) -> Path:
    """Create (or overwrite) the SQLite file and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    rng = np.random.default_rng(seed)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO suppliers VALUES (?,?,?,?)", SUPPLIERS)
    conn.executemany("INSERT INTO products VALUES (?,?,?,?,?)",
                     [(s, n, c, sup, cost) for s, n, c, sup, cost, _ in PRODUCTS])

    days = [AS_OF - timedelta(days=HISTORY_DAYS - i) for i in range(HISTORY_DAYS)]
    weekly = np.array([0.9, 0.85, 0.9, 0.95, 1.05, 1.25, 1.1])   # Mon..Sun
    sales, stock = [], []
    for sku, _, _, sup, _, base in PRODUCTS:
        lt_mean = next(s[2] for s in SUPPLIERS if s[0] == sup)
        for wh_i, wh in enumerate(WAREHOUSES):
            level = base * (1.0 if wh_i == 0 else rng.uniform(0.6, 1.3))
            trend = rng.uniform(-0.15, 0.25)                      # +/- drift over the window
            for i, d in enumerate(days):
                mu = level * weekly[d.weekday()] * (1 + trend * i / HISTORY_DAYS)
                units = int(rng.negative_binomial(5, 5 / (5 + mu)))   # over-dispersed counts
                sales.append((sku, wh, d.isoformat(), units))
            # Stock ranges from "about to run out" to "well covered", so the
            # recommendations are not all the same.
            cover_days = rng.choice([0.5, 1.5, 3, 5, 8, 14, 25], p=[.08, .12, .2, .2, .18, .14, .08])
            on_hand = int(round(level * cover_days))
            on_order = int(round(level * lt_mean)) if rng.random() < 0.25 else 0
            stock.append((sku, wh, on_hand, on_order))
    conn.executemany("INSERT INTO sales_daily VALUES (?,?,?,?)", sales)
    conn.executemany("INSERT INTO stock VALUES (?,?,?,?)", stock)
    conn.executemany("INSERT INTO meta VALUES (?,?)",
                     [("as_of", AS_OF.isoformat()), ("data_version", "1"), ("seed", str(seed))])
    conn.commit()
    conn.close()
    return path


def connect(path: str | Path, readonly: bool = True) -> sqlite3.Connection:
    uri = f"file:{Path(path).resolve()}" + ("?mode=ro" if readonly else "")
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def data_version(conn: sqlite3.Connection) -> str:
    """Changes whenever stock changes; the answer cache keys on it."""
    row = conn.execute("SELECT value FROM meta WHERE key='data_version'").fetchone()
    return row[0] if row else "0"


def bump_data_version(conn: sqlite3.Connection) -> None:
    conn.execute("UPDATE meta SET value = CAST(value AS INTEGER) + 1 WHERE key='data_version'")
    conn.commit()
