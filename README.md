# Bank Reconciliation Agent

A **LangGraph** agent that matches incoming bank payments to open invoices, the job accounts-receivable
teams do by hand every morning. It posts a match automatically only when the money adds up, sends
everything else to a person with ranked suggestions, and never closes an invoice on a guess.

[![CI](https://github.com/codeROCK-IZZY/bank-reconciliation-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/codeROCK-IZZY/bank-reconciliation-agent/actions/workflows/ci.yml)

**Stack:** Python 3.12+ · LangGraph 1.3 (human review with `interrupt`, checkpointer) · LangChain +
`langchain-anthropic` (optional memo reader, structured output) · pytest · ruff · mypy (strict) · GitHub
Actions

## The problem

Accounting software matches a payment when the memo contains the exact invoice number and the amount is
exact. Real bank lines rarely look like that:

| what the bank shows | why exact matching fails |
|---|---|
| `ACME LOGI INC` paying "Acme Logistics Inc." | the bank's version of the customer name |
| `INV-2026-10070` for invoice `INV-2026-10007` | a typo in the reference |
| 975.00 for a 1,000.00 invoice, memo `INTL WIRE` | the intermediary bank took a fee |
| one 2,140.50 transfer, memo `MONTHLY PAYMENT` | it pays three invoices at once |
| 1,000.50 for a 1,000.00 invoice | a small overpayment |
| 400.00 against a 1,000.00 invoice | a partial payment (must not close the invoice) |
| `INTEREST CREDIT`, `OWN ACCOUNT TRANSFER` | not a customer payment at all |

Getting this wrong is expensive in both directions: unmatched cash piles up in review, and a wrong
automatic match closes the wrong invoice, so a customer is chased for something already paid.

## How it works

1. **Payer names** are normalised (case, punctuation, legal suffixes such as Inc., LLC, Ltd) and compared
   with fuzzy matching plus a rule for truncated words ("ACME LOGI").
2. **Invoice references** are pulled from the memo; a reference one swap or one digit away from exactly
   one open invoice is corrected, but only if the payer also matches that invoice's customer.
3. **Amounts must reconcile** before anything is posted: exactly; or short by up to 40 (a wire fee, booked
   to bank charges); or over by up to 1 (held as a credit).
4. **Combinations**: a transfer that equals the sum of 2 or 3 of the customer's open invoices is posted
   only if exactly one combination fits.
5. **Ambiguity goes to people.** Two open invoices with the same amount, partial payments, and payers
   the agent cannot place all go to review, with the three closest suggestions.
6. **Review is checked too.** The LangGraph run pauses with the queue (`interrupt`) and resumes with the
   reviewer's choices; a choice whose amounts do not reconcile is rejected, and partial payments are
   recorded without closing the invoice.
7. **Optional Claude memo reader** proposes invoice numbers for free-text memos ("payment for March and
   April"). Its proposals only ever become review suggestions.

## Results

From `recon eval` ([full report](eval/reports/evaluation.md)): 5 generated months, 1,668 bank lines,
1,435 payments that can be matched in full. A posted match counts as correct only if it names exactly the
invoices the payment was for.

| configuration | matched automatically | wrong automatic matches | sent to review |
|---|---|---|---|
| **this agent** | **90.6%** | **0** (of 1,300 posted) | 202 |
| without fuzzy name matching | 72.4% | 0 | 177 |
| without wire-fee tolerance | 79.3% | 0 | 364 |
| without multi-invoice combinations | 83.9% | 0 | 298 |
| without typo-tolerant references | 90.5% | 0 | 198 |
| exact number and exact amount (common default) | 44.2% | 0 | 1,034 |

- In review, the right invoices are among the top three suggestions for **92%** of customer payments.
- Every partial payment (112) and every non-customer credit (121) stayed out of automatic posting.
- **Error analysis found one bug.** The first version posted 1 wrong match: when a memo named one invoice,
  it completed the amount with the *first* set of other open invoices that fitted, and two open invoices
  had the same amount. Completions now have to be unique, like every other rule, and ties go to review.
  This was found and fixed on the same generated data the table uses, so treat the 0 as "no known
  failure", not as a held-out guarantee.
- Typo correction adds little here because the name-and-unique-amount rule already catches most of those
  payments; it matters when a customer has several open invoices of the same amount.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
recon eval --gate
pytest
```

## Known limitations

- **Synthetic data.** Names, amounts and payment behaviour are generated. Real customers also pay in other
  currencies, net off credit notes, and use remittance advice sent by email; none of that is modelled.
- **Fee tolerance is a fixed 40** in the account currency; per-bank or per-country tolerances would be
  better.
- **One open-item list at a time**; no locking for two people reviewing the same queue.
- **The Claude memo reader is not evaluated** in CI (it costs money per run).

## License

MIT
