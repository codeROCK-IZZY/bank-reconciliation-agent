"""Score the matcher against the generated ground truth, with ablations and the exact-rules baseline.

A posted (auto) match is *correct* only if it names exactly the invoices the payment was for. Wrong
automatic matches are the costly error: they close the wrong invoices and hide the real ones as paid.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any

from .data import BankLine, generate
from .match import Decision, Matcher, Options, exact_rules


def run_matcher(seed: int, opts: Options) -> tuple[list[BankLine], list[Decision]]:
    invoices, lines, customers = generate(seed)
    m = Matcher(invoices, customers, opts)
    ordered = sorted(lines, key=lambda ln: (ln.booked, ln.id))
    return ordered, [m.decide(ln) for ln in ordered]


def score(lines: list[BankLine], decisions: list[Decision]) -> dict[str, Any]:
    by_id = {ln.id: ln for ln in lines}
    matchable = [ln for ln in lines if ln.truth and ln.kind != "partial payment"]
    auto = [d for d in decisions if d.outcome == "auto"]
    correct = [d for d in auto if set(d.invoices) == set(by_id[d.line].truth)]
    wrong = [d for d in auto if d not in correct]
    review = [d for d in decisions if d.outcome == "review"]
    with_truth = [d for d in review if by_id[d.line].truth]
    hit = [d for d in with_truth if any(set(s) == set(by_id[d.line].truth) for s in d.suggestions)]
    kinds = Counter(ln.kind for ln in lines)
    auto_by_kind = Counter(by_id[d.line].kind for d in correct)
    fees_ok = sum(abs(d.fee - by_id[d.line].fee) < 0.005 for d in correct if by_id[d.line].fee)
    return {
        "bank_lines": len(lines),
        "matchable": len(matchable),
        "auto": len(auto),
        "auto_correct": len(correct),
        "wrong_auto": len(wrong),
        "wrong_auto_kinds": Counter(by_id[d.line].kind for d in wrong),
        "coverage": round(len(correct) / len(matchable), 4),
        "precision": round(len(correct) / len(auto), 4) if auto else 1.0,
        "review": len(review),
        "review_suggestion_hit_rate": round(len(hit) / len(with_truth), 4) if with_truth else 0.0,
        "unidentified": sum(d.outcome == "unidentified" for d in decisions),
        "fees_booked_correctly": fees_ok,
        "by_kind": {k: f"{auto_by_kind.get(k, 0)}/{n}" for k, n in sorted(kinds.items())},
    }


def evaluate(seeds: tuple[int, ...] = (3, 4, 5, 6, 7)) -> dict[str, Any]:
    configs = {
        "full matcher (this project)": Options(),
        "without fuzzy name matching": replace(Options(), fuzzy_names=False),
        "without typo-tolerant invoice numbers": replace(Options(), fuzzy_refs=False),
        "without wire-fee tolerance": replace(Options(), fees=False),
        "without multi-invoice combinations": replace(Options(), combinations=False),
    }
    out: dict[str, Any] = {"seeds": list(seeds), "configs": {}}
    for name, opts in configs.items():
        parts = [score(*run_matcher(s, opts)) for s in seeds]
        out["configs"][name] = _merge(parts)
    base = []
    for s in seeds:
        invoices, lines, _ = generate(s)
        base.append(score(lines, exact_rules(invoices, lines)))
    out["configs"]["exact number + exact amount (common default)"] = _merge(base)
    return out


def _merge(parts: list[dict[str, Any]]) -> dict[str, Any]:
    tot = {
        k: sum(p[k] for p in parts)
        for k in ("bank_lines", "matchable", "auto", "auto_correct", "wrong_auto", "review", "unidentified", "fees_booked_correctly")
    }
    kinds: Counter[str] = Counter()
    for p in parts:
        kinds.update(p["wrong_auto_kinds"])
    by_kind: dict[str, list[int]] = {}
    for p in parts:
        for k, v in p["by_kind"].items():
            a, b = (int(x) for x in v.split("/"))
            by_kind.setdefault(k, [0, 0])
            by_kind[k][0] += a
            by_kind[k][1] += b
    return {
        **tot,
        "coverage": round(tot["auto_correct"] / tot["matchable"], 4),
        "precision": round(tot["auto_correct"] / tot["auto"], 4) if tot["auto"] else 1.0,
        "review_suggestion_hit_rate": round(sum(p["review_suggestion_hit_rate"] for p in parts) / len(parts), 4),
        "wrong_auto_kinds": dict(kinds),
        "by_kind": {k: f"{a}/{b}" for k, (a, b) in sorted(by_kind.items())},
    }
