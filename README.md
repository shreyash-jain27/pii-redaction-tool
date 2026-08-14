# PII Redaction Tool

Reads a `.docx` (a SEBI Red Herring Prospectus here) and writes a redacted copy
in which every piece of personally identifiable information is replaced by a
**consistent fake value** — every occurrence of a real name maps to the same
fake name, every real email to the same fake email, and so on, so the redacted
document still reads coherently.

```
Rashi Patil            -> John Doe
rashi.patil@gmail.com  -> john.doe@example.com
+91 9876543210         -> +91 12345 67645
```

## Quick start

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_lg          # ~560 MB, one-time

# Redact a document (writes "<name> - Redacted.docx" next to it)
python redact.py "../Red Herring Prospectus.docx" --report redaction_report.json

# Redact ad-hoc text on stdin
echo "Call Kushal Hegde at +91 98765 43210" | python redact.py --text -

# Run the evaluation and (re)generate EVALUATION.md
python evaluate.py --md EVALUATION.md
```

## Approach

A **hybrid** of statistical NER, validated regex, and a document-level
consistency sweep — no single technique covers all nine required PII types well.

1. **Microsoft Presidio + spaCy `en_core_web_lg`** does the heavy lifting.
   Presidio's built-in recognizers handle the structured types with real
   validation, not just pattern matching: emails, phone numbers (validated with
   the `phonenumbers` library), credit cards (Luhn check), and IP addresses.
   spaCy supplies the fuzzy types — `PERSON`, `ORGANIZATION`, `LOCATION`.

2. **Custom recognizers** (`pii_redactor/recognizers.py`) fill the gaps for an
   Indian prospectus:
   - `US_SSN` — dashed `AAA-GG-SSSS` (Presidio's built-in proved unreliable in
     this environment, and SSN is a hard requirement, so we own it explicitly);
   - `IN_PAN` — Indian PAN (`ABCPK1234L`), the local SSN analogue, with the
     4th-character holder-type check;
   - `DATE_OF_BIRTH` — a **context-gated** date matcher that fires *only* next to
     a birth cue ("date of birth", "DOB", "born on"). A prospectus is saturated
     with legitimate dates, so we never redact bare dates;
   - `IN_ADDRESS_PIN` — 6-digit PIN code, gated on address context, as the
     anchor for postal addresses;
   - `IssuerUrlRecognizer` — issuer/advisor web addresses.

3. **A domain keep-list** (`keeplist.py`) protects precision. A prospectus is
   full of named entities that are **not** private: regulators and exchanges
   (SEBI, NSE, BSE, RBI, NSDL), statutes (Companies Act, SEBI ICDR Regulations),
   finance/legal acronyms (IPO, QIB, EBITDA, PAN), and broad geography (India,
   Maharashtra). These are never redacted.

4. **A consistent fake-value factory** (`fake_values.py`) built on Faker (`en_IN`
   locale, seeded) maps each distinct real value to one stable fake, preserving
   shape where it matters (`+91` phones stay `+91`, PIN spacing is preserved).

5. **A gazetteer second pass** (`gazetteer.py`) lifts recall on names/orgs.
   Every name spaCy *did* catch is added to a gazetteer, then the whole document
   is swept again with case-insensitive, whitespace-flexible matching — so an
   ALL-CAPS cover-page `KUSHAL HEGDE` or a run-split `Sarthak   Malvadkar` that
   the statistical model missed still gets redacted, reusing the same fake value.

### Formatting-preserving `.docx` handling (`docx_io.py`)

Redaction is spliced into the individual `<w:t>` text nodes rather than
rebuilding paragraphs, so run-level bold/italic/size and paragraph styles
survive. It covers body paragraphs, tables (incl. nested), every header/footer,
and Word field codes (`HYPERLINK "mailto:..."`). A final pass scrubs PII from
**external** hyperlink targets in `.rels` and from document metadata
(`docProps/core.xml`, e.g. the author field) — while deliberately **leaving
internal relationship targets** (`media/imageN.jpeg`, headers, fonts) untouched
so the package stays valid.

## Extending it to a new PII type

1. Add a recognizer in `recognizers.py` (subclass `PatternRecognizer` for
   regex, or `EntityRecognizer` for logic) and register it in
   `custom_recognizers()`.
2. Add the entity name to `ENTITIES` in `engine.py`.
3. Add a fake generator for it in `FakeValueFactory._generators`.
4. Add a few labelled sentences (incl. a decoy) to `GOLD` in `evaluate.py`.

That's the whole contract — detection, replacement, and its test all live in one
obvious place each.

## Design choices & tradeoffs

- **Recall over precision, on purpose.** For a document meant to be fully
  de-identified, missing a real name is worse than over-redacting a heading. The
  tool leans toward redaction; the cost shows up as `ORGANIZATION` precision.
- **We do *not* redact Order/Ticket/CIN/ISIN/folio numbers or monetary
  figures** — they identify a transaction, not a person. This is a deliberate
  precision choice (verified by the negative-control decoys in the evaluation).
- **Dates are only redacted as dates of birth**, never generically.
- **City/state names are kept** for readability; the street line + PIN code that
  actually pinpoint an address are redacted.

## Known false positives / negatives

- **FP — cue words tagged as ORG.** spaCy occasionally mislabels words adjacent
  to PII ("SSN", "IP", "Email", "Permanent Account") as an organization and they
  get a fake company name. Privacy-safe, but slightly reduces readability.
- **FP — address fragments as ORG.** spaCy stretches an `ORG` span across an
  address ("MIDC Industrial Area, ... Maharashtra"), over-redacting it.
- **FN — PERSON labelled as ORG.** Some names (e.g. *Kushal Subbayya Hegde*) are
  tagged `ORGANIZATION`; they are still redacted, just under a different label,
  so this is not a leak — see the evaluation for why per-type PERSON recall
  understates true protection.
- **FN — city names in addresses** are intentionally kept (see above).

## Files

| Path | Purpose |
|---|---|
| `redact.py` | CLI entry point |
| `pii_redactor/engine.py` | Presidio wiring, overlap resolution, span model |
| `pii_redactor/recognizers.py` | custom recognizers (SSN, PAN, DOB, PIN, URL, ORG) |
| `pii_redactor/keeplist.py` | non-PII entities to preserve |
| `pii_redactor/fake_values.py` | consistent seeded fake generator |
| `pii_redactor/gazetteer.py` | second-pass recall sweep |
| `pii_redactor/docx_io.py` | formatting-preserving `.docx` read/redact/write |
| `evaluate.py` | labelled gold corpus + metrics harness |
| `EVALUATION.md` | generated evaluation report |
| `redaction_report.json` | per-type hit counts from the last run |
