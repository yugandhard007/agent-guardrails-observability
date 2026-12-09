import pytest

from inventory_agent.guardrails.tool_guard import ActionPolicy, ProductResolver, validate_warehouse


@pytest.mark.parametrize("q,sku", [("toothpaste mint", "PC-101"), ("PC-110", "PC-110"), ("dy-404", "DY-404"),
                                   ("shampo herbal", "PC-107"), ("yoghurt", "DY-405"), ("toilet_paper", "HH-303")])
def test_resolves(conn, q, sku):
    r = ProductResolver(conn).resolve(q)
    assert r.allowed and r.value == sku


@pytest.mark.parametrize("q", ["shaving", "bread", "toothpaste", "juice"])
def test_ambiguous_is_not_guessed(conn, q):
    r = ProductResolver(conn).resolve(q)
    assert not r.allowed and r.category == "ambiguous_product" and len(r.details["candidates"]) > 1


@pytest.mark.parametrize("q", ["", "laptop", "XX-999", "milk'; DROP TABLE stock; --"])
def test_rejects(conn, q):
    assert not ProductResolver(conn).resolve(q).allowed


def test_warehouse():
    assert validate_warehouse("pun-01").value == "PUN-01"
    assert validate_warehouse(None).allowed
    assert not validate_warehouse("ALL; --").allowed


def test_action_policy():
    p = ActionPolicy(max_actions_per_hour=2)
    assert p.check("attacker@evil.example", approved=True).category == "recipient_not_allowed"
    assert p.check("purchasing@example.com", approved=False).category == "needs_approval"
    assert p.check("purchasing@example.com", approved=True).allowed
    assert p.check("purchasing@example.com", approved=True).allowed
    assert p.check("purchasing@example.com", approved=True).category == "rate_limited"
