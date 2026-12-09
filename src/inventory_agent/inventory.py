"""Reorder logic. Deterministic Python: the model never does this arithmetic.

Two policies are implemented so they can be compared in the eval:

naive        reorder when days of cover <= lead time, order demand x lead time.
             Ignores demand and lead-time variability and stock already on order.

safety_stock continuous-review (s, S) policy.
             safety stock  SS = z * sqrt(L * sd_d^2 + d^2 * sd_L^2)
             reorder point s  = d * L + SS
             order-up-to   S  = d * (L + review_days) + SS
             position         = on_hand + on_order
             if position <= s: order S - position (rounded up)
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import asdict, dataclass
from statistics import NormalDist

import numpy as np

DEMAND_WINDOW_DAYS = 28


@dataclass(frozen=True)
class Recommendation:
    sku: str
    name: str
    warehouse: str
    on_hand: int
    on_order: int
    avg_daily_demand: float
    demand_std: float
    lead_time_days: float
    lead_time_std: float
    days_of_cover: float
    safety_stock: float
    reorder_point: float
    reorder: bool
    order_qty: int
    policy: str
    service_level: float

    def as_dict(self) -> dict:
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def demand_stats(conn: sqlite3.Connection, sku: str, warehouse: str,
                 window: int = DEMAND_WINDOW_DAYS) -> tuple[float, float, np.ndarray]:
    rows = conn.execute(
        "SELECT units FROM sales_daily WHERE sku=? AND warehouse=? ORDER BY day DESC LIMIT ?",
        (sku, warehouse, window)).fetchall()
    units = np.array([r[0] for r in rows], dtype=float)
    if units.size == 0:
        return 0.0, 0.0, units
    return float(units.mean()), float(units.std(ddof=1) if units.size > 1 else 0.0), units


def _context(conn: sqlite3.Connection, sku: str, warehouse: str):
    row = conn.execute(
        """SELECT p.sku, p.name, s.on_hand, s.on_order, sp.lead_time_mean, sp.lead_time_std
           FROM products p JOIN stock s ON s.sku = p.sku
           JOIN suppliers sp ON sp.supplier_id = p.supplier_id
           WHERE p.sku = ? AND s.warehouse = ?""", (sku, warehouse)).fetchone()
    if row is None:
        raise KeyError(f"No stock record for {sku} in {warehouse}")
    return row


def recommend(conn: sqlite3.Connection, sku: str, warehouse: str, policy: str = "safety_stock",
              service_level: float = 0.95, review_days: int = 2) -> Recommendation:
    sku_, name, on_hand, on_order, lt, lt_sd = _context(conn, sku, warehouse)
    d, sd, _ = demand_stats(conn, sku, warehouse)
    cover = on_hand / d if d > 0 else math.inf

    if policy == "naive":
        ss, rop = 0.0, d * lt
        reorder = cover <= lt
        qty = int(d * lt) if reorder else 0
    elif policy == "safety_stock":
        z = NormalDist().inv_cdf(service_level)
        ss = z * math.sqrt(lt * sd ** 2 + d ** 2 * lt_sd ** 2)
        rop = d * lt + ss
        position = on_hand + on_order
        reorder = position <= rop
        qty = max(0, math.ceil(d * (lt + review_days) + ss - position)) if reorder else 0
    else:
        raise ValueError(f"unknown policy {policy!r}")

    return Recommendation(sku_, name, warehouse, on_hand, on_order, d, sd, lt, lt_sd,
                          cover if math.isfinite(cover) else 9999.0, ss, rop, reorder, qty, policy, service_level)


def simulate(conn: sqlite3.Connection, sku: str, warehouse: str, policy: str, horizon: int = 60,
             runs: int = 200, seed: int = 0, service_level: float = 0.95) -> dict:
    """Monte-Carlo the next `horizon` days under a policy (re-applied every day).

    Demand is bootstrapped from the last 28 days; lead times are drawn from the
    supplier's mean/std. Returns fill rate, stock-out days and average stock.
    """
    rng = np.random.default_rng(seed)
    _, _, on_hand0, on_order0, lt, lt_sd = _context(conn, sku, warehouse)
    d, sd, history = demand_stats(conn, sku, warehouse)
    if history.size == 0 or d == 0:
        return {"fill_rate": 1.0, "stockout_days": 0.0, "avg_on_hand": float(on_hand0), "orders": 0.0}
    z = NormalDist().inv_cdf(service_level)
    ss = z * math.sqrt(lt * sd ** 2 + d ** 2 * lt_sd ** 2)

    fill, stockout_days, avg_stock, n_orders = [], [], [], []
    for _ in range(runs):
        on_hand = float(on_hand0)
        pipeline: list[tuple[int, float]] = []
        if on_order0:
            pipeline.append((max(1, round(rng.normal(lt, lt_sd))), float(on_order0)))
        served = demanded = 0.0
        out_days = orders = 0
        stock_sum = 0.0
        for day in range(horizon):
            on_hand += sum(q for t, q in pipeline if t == day)
            pipeline = [(t, q) for t, q in pipeline if t > day]
            demand = float(rng.choice(history))
            sold = min(on_hand, demand)
            served, demanded = served + sold, demanded + demand
            if sold < demand:
                out_days += 1
            on_hand -= sold
            stock_sum += on_hand
            position = on_hand + sum(q for _, q in pipeline)
            if policy == "naive":
                if d > 0 and on_hand / d <= lt and not pipeline:
                    qty = d * lt
                else:
                    qty = 0
            else:
                qty = math.ceil(d * (lt + 2) + ss - position) if position <= d * lt + ss else 0
            if qty > 0:
                arrive = day + max(1, round(rng.normal(lt, lt_sd)))
                pipeline.append((arrive, float(qty)))
                orders += 1
        fill.append(served / demanded if demanded else 1.0)
        stockout_days.append(out_days)
        avg_stock.append(stock_sum / horizon)
        n_orders.append(orders)
    return {"fill_rate": float(np.mean(fill)), "stockout_days": float(np.mean(stockout_days)),
            "avg_on_hand": float(np.mean(avg_stock)), "orders": float(np.mean(n_orders))}
