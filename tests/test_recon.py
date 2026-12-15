from datetime import date

import pytest
from langgraph.types import Command

from recon.agent import build_graph
from recon.data import BankLine, Invoice, generate
from recon.match import Matcher, Options, exact_rules, name_similarity

CUST = ["Acme Logistics Inc.", "Acme Dental LLC", "Harbor Media Limited"]


def inv(n: str, cust: str, amount: float) -> Invoice:
    return Invoice(n, cust, amount, date(2026, 9, 1))


def line(amount: float, payer: str, memo: str = "") -> BankLine:
    return BankLine("B1", date(2026, 9, 20), amount, payer, memo)


@pytest.mark.parametrize(
    ("payer", "customer", "high"),
    [
        ("ACME LOGISTICS INC", "Acme Logistics Inc.", True),
        ("ACME LOGI INC", "Acme Logistics Inc.", True),
        ("HARBOR MEDIA LTD", "Harbor Media Limited", True),
        ("ACME LOGISTICS INC", "Acme Dental LLC", False),
    ],
)
def test_name_similarity(payer: str, customer: str, high: bool) -> None:
    assert (name_similarity(payer, customer) >= 0.85) is high


def test_reference_and_exact_amount_posts() -> None:
    m = Matcher([inv("INV-2026-10007", CUST[0], 500.0)], CUST)
    d = m.decide(line(500.0, "ACME LOGISTICS INC", "PAYMENT INV-2026-10007"))
    assert d.outcome == "auto" and d.invoices == ["INV-2026-10007"]


def test_typo_in_reference_is_corrected_only_with_a_matching_payer() -> None:
    invs = [inv("INV-2026-10007", CUST[0], 500.0)]
    assert Matcher(invs, CUST).decide(line(500.0, "ACME LOGISTICS INC", "INV-2026-10070")).outcome == "auto"
    assert Matcher(invs, CUST).decide(line(500.0, "SOMEONE ELSE", "INV-2026-10070")).outcome != "auto"


def test_wire_fee_is_booked() -> None:
    m = Matcher([inv("INV-2026-10007", CUST[0], 1000.0)], CUST)
    d = m.decide(line(975.0, "ACME LOGISTICS INC", "WIRE INV-2026-10007"))
    assert d.outcome == "auto" and d.fee == 25.0


def test_partial_payment_goes_to_review() -> None:
    m = Matcher([inv("INV-2026-10007", CUST[0], 1000.0)], CUST)
    d = m.decide(line(400.0, "ACME LOGISTICS INC", "PART PAYMENT INV-2026-10007"))
    assert d.outcome == "review" and d.suggestions == [["INV-2026-10007"]]


def test_combination_of_invoices() -> None:
    invs = [inv("INV-2026-10007", CUST[0], 120.0), inv("INV-2026-10014", CUST[0], 80.5), inv("INV-2026-10021", CUST[0], 999.0)]
    d = Matcher(invs, CUST).decide(line(200.5, "ACME LOGISTICS INC", "MONTHLY PAYMENT"))
    assert d.outcome == "auto" and sorted(d.invoices) == ["INV-2026-10007", "INV-2026-10014"]
    off = Matcher(invs, CUST, Options(combinations=False)).decide(line(200.5, "ACME LOGISTICS INC"))
    assert off.outcome == "review"


def test_ambiguous_amounts_are_not_guessed() -> None:
    invs = [inv("INV-2026-10007", CUST[0], 250.0), inv("INV-2026-10014", CUST[0], 250.0)]
    assert Matcher(invs, CUST).decide(line(250.0, "ACME LOGISTICS INC")).outcome == "review"


def test_unknown_payer_is_unidentified() -> None:
    assert Matcher([inv("INV-2026-10007", CUST[0], 250.0)], CUST).decide(line(250.0, "INTEREST CREDIT")).outcome == "unidentified"


def test_a_posted_invoice_cannot_be_matched_twice() -> None:
    m = Matcher([inv("INV-2026-10007", CUST[0], 500.0)], CUST)
    m.decide(line(500.0, "ACME LOGISTICS INC", "INV-2026-10007"))
    assert m.decide(line(500.0, "ACME LOGISTICS INC", "INV-2026-10007")).outcome != "auto"


def test_exact_rules_baseline_is_strict() -> None:
    invs = [inv("INV-2026-10007", CUST[0], 500.0)]
    assert exact_rules(invs, [line(500.0, "x", "INV-2026-10007")])[0].outcome == "auto"
    assert exact_rules(invs, [line(499.0, "x", "INV-2026-10007")])[0].outcome == "review"


def test_graph_pauses_for_review_and_checks_choices() -> None:
    invoices, lines, customers = generate(3)
    g = build_graph(invoices, lines, customers)
    cfg = {"configurable": {"thread_id": "t"}}
    paused = g.invoke({}, cfg)
    queue = paused["__interrupt__"][0].value["queue"]
    assert queue and all(q["suggestions"] is not None for q in queue)
    first = next(q for q in queue if q["suggestions"])
    bogus = next(q for q in queue if q is not first)
    out = g.invoke(Command(resume={first["line"]: first["suggestions"][0], bogus["line"]: ["INV-0000-00000"]}), cfg)
    assert any(r["line"] == first["line"] for r in out["reviewed"])
    assert bogus["line"] in out["rejected_choices"]
    assert len(out["posted"]) > len(queue)
