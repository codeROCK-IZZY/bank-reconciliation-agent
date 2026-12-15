"""Synthetic accounts-receivable data: open invoices and the bank credits that pay them.

Bank lines are messy the way real ones are: the payer name is the bank's version of the customer
("ACME HOLDINGS LTD" for "Acme Holdings Limited"), invoice numbers in the memo have typos or are missing,
wire fees are deducted, one transfer pays several invoices, some payments are partial, and some credits
have nothing to do with customers. Every bank line carries the true answer for scoring.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta

BASES = [
    "Acme",
    "Brightline",
    "Cedar",
    "Delta",
    "Evergreen",
    "Falcon",
    "Granite",
    "Harbor",
    "Ironwood",
    "Juniper",
    "Keystone",
    "Lakeside",
    "Meridian",
    "Northwind",
    "Oakridge",
    "Pinnacle",
    "Quarry",
    "Riverside",
    "Summit",
    "Tidewater",
    "Union",
    "Vanguard",
    "Willow",
    "Yellowstone",
    "Zenith",
    "Atlas",
    "Beacon",
    "Crescent",
    "Dover",
    "Elm",
]
KINDS = ["Logistics", "Dental", "Bakery", "Consulting", "Roofing", "Media", "Fitness", "Supply", "Studios", "Labs"]
SUFFIX = [("Inc.", "INC"), ("LLC", "LLC"), ("Ltd", "LTD"), ("Limited", "LTD"), ("Corporation", "CORP"), ("Co.", "CO")]


@dataclass(frozen=True)
class Invoice:
    number: str
    customer: str
    amount: float
    issued: date


@dataclass
class BankLine:
    id: str
    booked: date
    amount: float
    payer: str
    memo: str
    truth: list[str] = field(default_factory=list)  # invoice numbers this pays ([] = not a customer payment)
    kind: str = ""
    fee: float = 0.0


def _bank_name(rng: random.Random, legal: str) -> str:
    """How the payer's bank writes the customer's name."""
    base, kind, suffix = legal.split(" ", 2)
    short = dict(SUFFIX)[suffix]
    style = rng.random()
    if style < 0.35:
        return f"{base} {kind} {short}".upper()
    if style < 0.55:
        return f"{base.upper()} {kind[:4].upper()} {short}"
    if style < 0.7:
        return f"{base} {kind}".upper()
    if style < 0.8:
        return f"{base[:-1] if len(base) > 5 else base}{kind[0]} {short}".upper()  # truncated / mangled
    return legal


def _typo(rng: random.Random, number: str) -> str:
    digits = [i for i, ch in enumerate(number) if ch.isdigit()]
    i = rng.choice(digits[-5:-1])
    s = list(number)
    s[i], s[i + 1] = s[i + 1], s[i]
    return "".join(s) if "".join(s) != number else number[:-1] + str((int(number[-1]) + 1) % 10)


def generate(seed: int = 3, customers: int = 60, invoices: int = 420) -> tuple[list[Invoice], list[BankLine], list[str]]:
    rng = random.Random(seed)
    names: list[str] = []
    while len(names) < customers:
        candidate = f"{rng.choice(BASES)} {rng.choice(KINDS)} {rng.choice(SUFFIX)[0]}"
        if candidate.split(" ", 2)[:2] not in [x.split(" ", 2)[:2] for x in names]:
            names.append(candidate)
    start = date(2026, 9, 1)
    invs: list[Invoice] = []
    for i in range(invoices):
        cust = rng.choice(names)
        amount = round(rng.choice([rng.uniform(80, 900), rng.uniform(900, 6000), rng.choice([250.0, 500.0, 1200.0, 99.0])]), 2)
        invs.append(Invoice(f"INV-2026-{10000 + i * 7:05d}", cust, amount, start + timedelta(days=rng.randint(0, 75))))
    by_customer: dict[str, list[Invoice]] = {}
    for inv in invs:
        by_customer.setdefault(inv.customer, []).append(inv)

    lines: list[BankLine] = []
    unpaid = invs[:]
    rng.shuffle(unpaid)
    n = 0

    def add(amount: float, payer: str, memo: str, truth: list[Invoice], kind: str, booked: date, fee: float = 0.0) -> None:
        nonlocal n
        n += 1
        lines.append(BankLine(f"B{n:04d}", booked, round(amount, 2), payer, memo, [t.number for t in truth], kind, fee))

    def paid_on(inv: Invoice) -> date:
        return inv.issued + timedelta(days=rng.randint(3, 45))

    while unpaid:
        inv = unpaid.pop()
        payer = _bank_name(rng, inv.customer)
        r = rng.random()
        if r < 0.32:
            add(inv.amount, payer, f"PAYMENT {inv.number}", [inv], "exact with reference", paid_on(inv))
        elif r < 0.47:
            add(inv.amount, payer, rng.choice(["PAYMENT", "TRANSFER", "SUPPLIER PAYMENT", ""]), [inv], "amount and name only", paid_on(inv))
        elif r < 0.55:
            add(inv.amount, payer, f"INV {_typo(rng, inv.number)}", [inv], "typo in reference", paid_on(inv))
        elif r < 0.65:
            fee = round(rng.uniform(8, 35), 2)
            add(inv.amount - fee, payer, rng.choice([f"WIRE {inv.number}", "INTL WIRE"]), [inv], "wire fee deducted", paid_on(inv), fee)
        elif r < 0.75:
            others = [x for x in by_customer[inv.customer] if x in unpaid][: rng.randint(1, 2)]
            for o in others:
                unpaid.remove(o)
            group = [inv, *others]
            memo = rng.choice([" ".join(g.number for g in group), f"INVOICES {group[0].number} ETC", "MONTHLY PAYMENT"])
            add(sum(g.amount for g in group), payer, memo, group, "one transfer, several invoices", max(paid_on(g) for g in group))
        elif r < 0.81:
            part = round(inv.amount * rng.choice([0.5, 0.25, 0.4]), 2)
            add(part, payer, f"PART PAYMENT {inv.number}", [inv], "partial payment", paid_on(inv))
        elif r < 0.84:
            add(inv.amount + rng.choice([0.01, 0.5, 1.0]), payer, f"{inv.number}", [inv], "small overpayment", paid_on(inv))
        else:
            continue  # still open: not every invoice gets paid this month
    for _ in range(int(len(lines) * 0.08)):
        add(
            round(rng.uniform(20, 3000), 2),
            rng.choice(["OWN ACCOUNT TRANSFER", "INTEREST CREDIT", "STRIPE PAYOUT", "TAX REFUND IRS"]),
            rng.choice(["", "MONTHLY", "REF 88231"]),
            [],
            "not a customer payment",
            start + timedelta(days=rng.randint(10, 100)),
        )
    rng.shuffle(lines)
    return invs, lines, names
