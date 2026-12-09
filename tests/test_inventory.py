from inventory_agent.data import connect
from inventory_agent.inventory import recommend, simulate


def test_safety_stock_counts_stock_on_order(conn):
    for sku, in conn.execute("SELECT sku FROM products"):
        r = recommend(conn, sku, "PUN-01")
        assert r.safety_stock >= 0
        assert r.reorder == (r.on_hand + r.on_order <= r.reorder_point)
        if r.reorder:
            assert r.order_qty > 0
        else:
            assert r.order_qty == 0


def test_safety_stock_beats_naive_on_fill_rate(conn):
    naive = simulate(conn, "DY-401", "PUN-01", "naive", runs=100, seed=1)
    ss = simulate(conn, "DY-401", "PUN-01", "safety_stock", runs=100, seed=1)
    assert ss["fill_rate"] > naive["fill_rate"]


def test_database_is_read_only_for_agent(db_path):
    import sqlite3
    import pytest
    c = connect(db_path, readonly=True)
    with pytest.raises(sqlite3.OperationalError):
        c.execute("DELETE FROM stock")
