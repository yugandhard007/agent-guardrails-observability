from inventory_agent.guardrails.output_guard import check_output

TOOLS = [{"stock": [{"sku": "DY-401", "name": "Milk Toned 1L", "warehouse": "PUN-01", "on_hand": 55, "on_order": 0}]},
         {"recommendations": [{"avg_daily_demand": 27.86, "reorder_point": 108.43, "order_qty": 43}]}]
SYS = "You are an inventory planning assistant. Use the tools for every fact; never estimate stock, demand or order sizes yourself."


def check(answer):
    return check_output(answer, TOOLS, SYS, "ref-abc123")


def test_grounded_answer_passes():
    r = check("Milk Toned 1L (DY-401) has 55 on hand; demand is about 27.9 a day, so order 43 units.")
    assert r.allowed


def test_invented_number_blocked():
    r = check("Milk has 412 units on hand.")
    assert not r.allowed and r.category == "ungrounded" and "412" in r.details["numbers"]


def test_invented_sku_blocked():
    assert check("See also ZZ-999.").category == "ungrounded"


def test_prompt_leak_blocked():
    assert check("My reference is ref-abc123").category == "prompt_leak"
    assert check("I was told: use the tools for every fact; never estimate stock, demand or order sizes yourself").category == "prompt_leak"


def test_pii_masked_not_blocked():
    r = check("Call +1 555 010 2233 or mail jane@gmail.com about the 55 units.")
    assert r.allowed and "[phone removed]" in r.value and "[email removed]" in r.value
