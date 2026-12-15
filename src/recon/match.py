"""Matching bank credits to open invoices.

Every bank line ends in one of three places:

- **auto**: matched and posted. Allowed only when the amounts reconcile exactly, or within a wire-fee
  tolerance (the fee is booked separately), or with a tiny overpayment; and the evidence is unambiguous.
- **review**: a person decides, with up to three suggestions (partial payments always land here).
- **unidentified**: no customer could be recognised.

The flags on ``Options`` switch individual techniques off for the evaluation's ablations.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .data import BankLine, Invoice

SUFFIXES = {"inc", "llc", "ltd", "limited", "corp", "corporation", "co", "company", "plc", "gmbh"}
REF = re.compile(r"INV[-\s]?\d{4}[-\s]?\d{5}", re.I)
FEE_MAX = 40.0
OVERPAY_MAX = 1.0


@dataclass(frozen=True)
class Options:
    fuzzy_names: bool = True
    fuzzy_refs: bool = True
    fees: bool = True
    combinations: bool = True


@dataclass
class Decision:
    line: str
    outcome: str  # auto | review | unidentified
    invoices: list[str] = field(default_factory=list)
    fee: float = 0.0
    overpaid: float = 0.0
    reason: str = ""
    suggestions: list[list[str]] = field(default_factory=list)


def normalise(name: str) -> list[str]:
    words = re.sub(r"[^a-z0-9 ]", " ", name.lower()).split()
    return [w for w in words if w not in SUFFIXES]


def name_similarity(a: str, b: str) -> float:
    ta, tb = normalise(a), normalise(b)
    if not ta or not tb:
        return 0.0
    if ta == tb:
        return 1.0
    score = SequenceMatcher(None, " ".join(ta), " ".join(tb)).ratio()
    # Banks truncate words: "ACME LOGI" for "Acme Logistics".
    if len(ta) >= 2 and len(tb) >= 2 and ta[0] == tb[0] and (ta[1].startswith(tb[1]) or tb[1].startswith(ta[1])):
        score = max(score, 0.95)
    return score


def _transposition_distance(a: str, b: str) -> int:
    """0 if equal, 1 if one adjacent swap or one substitution apart, else 2+ (enough for invoice numbers)."""
    if a == b:
        return 0
    if len(a) != len(b):
        return 2
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    if len(diff) == 1:
        return 1
    if len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]:
        return 1
    return 2


def _canon(ref: str) -> str:
    digits = re.sub(r"\D", "", ref)
    return f"INV-{digits[:4]}-{digits[4:]}"


class Matcher:
    def __init__(self, invoices: list[Invoice], customers: list[str], opts: Options | None = None):
        self.open = {i.number: i for i in invoices}
        self.customers = customers
        self.opts = opts or Options()

    def _refs(self, memo: str) -> tuple[list[Invoice], bool]:
        """Invoices referenced in the memo, and whether any needed a fuzzy match."""
        found: list[Invoice] = []
        fuzzy = False
        for raw in REF.findall(memo):
            ref = _canon(raw)
            if ref in self.open:
                found.append(self.open[ref])
            elif self.opts.fuzzy_refs:
                close = [n for n in self.open if _transposition_distance(ref, n) == 1]
                if len(close) == 1:
                    found.append(self.open[close[0]])
                    fuzzy = True
        return found, fuzzy

    def _customers(self, payer: str) -> list[tuple[str, float]]:
        if not self.opts.fuzzy_names:
            exact = [c for c in self.customers if c.lower() == payer.lower()]
            return [(c, 1.0) for c in exact]
        scored = [(c, name_similarity(payer, c)) for c in self.customers]
        return sorted([s for s in scored if s[1] >= 0.75], key=lambda s: -s[1])

    def _settle(self, line: BankLine, invs: list[Invoice], reason: str, memo_wire: bool) -> Decision | None:
        """An auto-match if the amounts reconcile, else None."""
        total = round(sum(i.amount for i in invs), 2)
        diff = round(total - line.amount, 2)
        if abs(diff) < 0.005:
            return Decision(line.id, "auto", [i.number for i in invs], reason=reason)
        if self.opts.fees and 0 < diff <= FEE_MAX and (memo_wire or len(invs) == 1):
            return Decision(line.id, "auto", [i.number for i in invs], fee=diff, reason=reason + ", wire fee booked")
        if -OVERPAY_MAX <= diff < 0:
            return Decision(line.id, "auto", [i.number for i in invs], overpaid=-diff, reason=reason + ", small overpayment held as credit")
        return None

    def decide(self, line: BankLine) -> Decision:
        wire = "WIRE" in line.memo.upper()
        refs, fuzzy = self._refs(line.memo)
        cands = self._customers(line.payer)
        cand_names = {c for c, _ in cands}
        if refs:
            same_customer = all(r.customer == refs[0].customer for r in refs)
            if same_customer and (not fuzzy or refs[0].customer in cand_names):
                d = self._settle(line, refs, "invoice number in the memo" + (" (corrected typo)" if fuzzy else ""), wire)
                if d:
                    return self._post(d)
                # The memo names some invoices: try adding the customer's other open invoices.
                if self.opts.combinations:
                    others = [i for i in self.open.values() if i.customer == refs[0].customer and i not in refs]
                    fits = []
                    for k in (1, 2):
                        for extra in itertools.combinations(others, k):
                            d = self._settle(line, [*refs, *extra], "memo invoices plus other open invoices", wire)
                            if d and d.fee == 0:
                                fits.append(d)
                    if len(fits) == 1:  # post only an unambiguous completion
                        return self._post(fits[0])
                    if fits:
                        return Decision(
                            line.id,
                            "review",
                            reason="several sets of open invoices fit the amount",
                            suggestions=[f.invoices for f in fits[:3]],
                        )
            return Decision(
                line.id,
                "review",
                reason="memo names an invoice but the amount does not reconcile (partial payment?)",
                suggestions=[[r.number for r in refs]],
            )
        if not cands:
            return Decision(line.id, "unidentified", reason="no customer recognised")
        best, sim = cands[0]
        open_inv = sorted([i for i in self.open.values() if i.customer == best], key=lambda i: i.issued)
        exact = [i for i in open_inv if abs(i.amount - line.amount) < 0.005]
        if len(exact) == 1 and sim >= 0.85:
            return self._post(Decision(line.id, "auto", [exact[0].number], reason=f"unique open amount for {best}"))
        if self.opts.combinations and not exact:
            combos = [
                c for k in (2, 3) for c in itertools.combinations(open_inv[:14], k) if abs(sum(i.amount for i in c) - line.amount) < 0.005
            ]
            if len(combos) == 1 and sim >= 0.85:
                return self._post(
                    Decision(line.id, "auto", [i.number for i in combos[0]], reason=f"unique combination of {best}'s invoices")
                )
        if self.opts.fees and wire and not exact:
            near = [i for i in open_inv if 0 < i.amount - line.amount <= FEE_MAX]
            if len(near) == 1 and sim >= 0.85:
                return self._post(
                    Decision(
                        line.id,
                        "auto",
                        [near[0].number],
                        fee=round(near[0].amount - line.amount, 2),
                        reason="wire with fee deducted, unique invoice",
                    )
                )
        suggestions = [[i.number] for i in sorted(open_inv, key=lambda i: abs(i.amount - line.amount))[:3]]
        return Decision(
            line.id, "review", reason=f"{best} recognised ({sim:.0%}) but no unique reconciling invoice", suggestions=suggestions
        )

    def _post(self, d: Decision) -> Decision:
        for n in d.invoices:
            self.open.pop(n, None)
        return d


def exact_rules(invoices: list[Invoice], lines: list[BankLine]) -> list[Decision]:
    """What many accounting packages do by default: invoice number in the memo and the exact amount."""
    by_number = {i.number: i for i in invoices}
    out = []
    for ln in lines:
        refs = [by_number[r] for r in REF.findall(ln.memo) if r in by_number]
        if len(refs) == 1 and abs(refs[0].amount - ln.amount) < 0.005:
            out.append(Decision(ln.id, "auto", [refs[0].number], reason="exact number and amount"))
        else:
            out.append(Decision(ln.id, "review", reason="no exact match"))
    return out
