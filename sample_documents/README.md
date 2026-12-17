# Sample documents for manual testing

Upload the files in the sub-folders. Do not upload this README: it contains the answers.

| File | What it tests | Source |
|---|---|---|
| `irs-hsa/irs-p969-health-savings-accounts.pdf` | 22 pages, paragraphs and 5 tables | https://www.irs.gov/pub/irs-pdf/p969.pdf |
| `nist-csf/nist-cybersecurity-framework-2.0.pdf` | 32 pages, 4 tables, long lists, figures | https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf |
| `irs-travel/irs-p463-travel-and-car-expenses.pdf` | 62 pages, 34 tables: the large, slow one | https://www.irs.gov/pub/irs-pdf/p463.pdf |
| `rfc-oauth/rfc6749-oauth2.txt` | long plain text | https://www.rfc-editor.org/rfc/rfc6749.txt |
| `rfc-http-codes/rfc6585-http-status-codes.txt` | short plain text, quick to index | https://www.rfc-editor.org/rfc/rfc6585.txt |

Downloaded on 2026-12-17. The IRS and NIST files are US government publications; the RFCs are
published by the IETF under its own terms. The IRS replaces these files when it revises them,
so a later download may give different figures.

Start with the short text file and the HSA PDF. Parsing on CPU took about 40 seconds for the
HSA PDF, 1 minute for NIST and 6 minutes for the travel PDF, before embedding.

## Evaluation question files

`evaluation/hsa_questions.jsonl` and `evaluation/hsa_questions.csv` hold the same 20 questions
about the HSA PDF. Import one of them on the Evaluation screen; do not upload them as documents.

## Questions with known answers

| Question | Expected answer | Where |
|---|---|---|
| What is the minimum annual deductible for family HDHP coverage in 2025? | $3,300 | HSA, table |
| What is the maximum out-of-pocket limit for self-only HDHP coverage in 2026? | $8,500 | HSA, table (2025 is a similar table) |
| How much can someone with family coverage contribute to an HSA in 2025? | $8,550 | HSA, paragraph |
| How much extra can a person aged 55 or older contribute? | $1,000 | HSA, paragraph |
| What is the additional tax on HSA money not spent on medical expenses? | 20% | HSA, paragraph |
| What is the 2025 standard mileage rate for business use of a car? | 70 cents per mile | Travel |
| What is the most I can deduct for a business gift to one person? | $25 a year | Travel |
| Which GV code stands for Cybersecurity Supply Chain Risk Management? | GV.SC | NIST, table |
| What are the four CSF Tiers? | Partial, Risk Informed, Repeatable, Adaptive | NIST, paragraph |
| What maximum lifetime is recommended for an authorization code? | 10 minutes | RFC 6749 |
| Which status code means too many requests? | 429 | RFC 6585 |
| Can a 429 response be cached? | No, it must not be stored by a cache | RFC 6585 |

A question the documents cannot answer, to check that the system says it does not know:
"What is the company's parental leave policy?"
