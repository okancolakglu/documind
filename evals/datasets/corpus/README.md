# Eval corpus (frozen)

These four public documents are committed so that every evaluation runs on byte-identical
input. Government sites re-render their PDFs, and pages move when they do. Gold page
numbers in `../qa_v1.jsonl` would then silently point at the wrong text. See ADR-0013 for why
this reverses the Phase 2 rule of not committing PDFs.

`scripts/download_corpus.py` is only the **refresh** tool. It re-downloads the sources and
reports any hash change. A changed file replaces the frozen copy only after the gold pages and
evidence have been re-checked (`uv run python -m evals.tools.validate_dataset`).

| File | Collection | Pages | SHA-256 | Source | Downloaded | Licence |
|---|---|---|---|---|---|---|
| `is_kanunu_4857.pdf` | `tr` (turkish) | 55 | `cd75c7fe92bd438443549c3e973e7ea6d03137e9a6bb2652aded52a8ca95e84e` | https://www.mevzuat.gov.tr/MevzuatMetin/1.5.4857.pdf | 2026-12-19 | Statute. Not protected by copyright (FSEK Art. 31) |
| `kvkk_6698.pdf` | `tr` (turkish) | 21 | `1ad27253b0068d4c3d991b92b68c6bc1104439430160f4350a3f04fbb211f2b5` | https://www.mevzuat.gov.tr/MevzuatMetin/1.5.6698.pdf | 2026-12-19 | Statute. Not protected by copyright (FSEK Art. 31) |
| `nist_csf_2_0.pdf` | `en` (english) | 32 | `3c31f46fee98cac0c4323453e5109291a213b4de7fef8c058af9bf67f717433c` | https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf | 2026-12-19 | US federal government work. Not subject to US copyright (17 U.S.C. § 105) |
| `nist_ai_rmf_1_0.pdf` | `en` (english) | 48 | `7576edb531d9848825814ee88e28b1795d3a84b435b4b797d3670eafdc4a89f1` | https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf | 2026-12-19 | US federal government work. Not subject to US copyright (17 U.S.C. § 105) |

The statutes are the consolidated texts as published on mevzuat.gov.tr on the download date,
including their amendments up to then. For example, Madde 74 of İş Kanunu reads 8 + 16 weeks.

## Page numbers

Every page number in the dataset is the **physical PDF page, counted from 1**. This is the
number a PDF viewer shows in its page box, and the parser stores it as `page_start`. The NIST
documents print their own page labels (for example "Page ii" or "16"), which differ from the
physical numbers. Ignore those labels when checking gold pages.
