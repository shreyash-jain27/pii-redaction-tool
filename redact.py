#!/usr/bin/env python
"""Redact PII from a .docx document, replacing it with consistent fake values.

Usage
-----
    python redact.py "Red Herring Prospectus.docx"
    python redact.py input.docx -o output.docx --report report.json
    echo "Call Kushal Hegde at +91 98765 43210" | python redact.py --text -

Examples of what gets redacted: names, emails, phone numbers, company names,
addresses, SSNs, credit-card numbers, dates of birth, IP addresses and Indian
PANs. See README.md for the full design.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from pii_redactor import RedactionEngine
from pii_redactor.docx_io import redact_docx


def _build_engine(args) -> RedactionEngine:
    t0 = time.time()
    print(f"[+] Loading spaCy model '{args.model}' + Presidio ...", file=sys.stderr)
    engine = RedactionEngine(
        spacy_model=args.model,
        threshold=args.threshold,
        seed=args.seed,
    )
    print(f"[+] Engine ready in {time.time() - t0:.1f}s", file=sys.stderr)
    return engine


def _run_docx(args, engine: RedactionEngine) -> None:
    in_path = Path(args.input)
    out_path = (
        Path(args.output)
        if args.output
        else in_path.with_name(in_path.stem + " - Redacted.docx")
    )

    print(f"[+] Redacting '{in_path.name}' ...", file=sys.stderr)
    t0 = time.time()
    counts = redact_docx(str(in_path), str(out_path), engine)
    dt = time.time() - t0

    total = sum(counts.values())
    print(f"[+] Done in {dt:.1f}s — {total} redactions", file=sys.stderr)
    print(f"[+] Output: {out_path}", file=sys.stderr)
    for entity, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"      {entity:<16} {n}", file=sys.stderr)

    if args.report:
        report = {
            "input": str(in_path),
            "output": str(out_path),
            "seconds": round(dt, 2),
            "total_redactions": total,
            "counts_by_entity": counts,
        }
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[+] Report written to {args.report}", file=sys.stderr)


def _run_text(args, engine: RedactionEngine) -> None:
    raw = sys.stdin.read() if args.input == "-" else args.input
    sys.stdout.write(engine.redact_text(raw))
    if not raw.endswith("\n"):
        sys.stdout.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Path to input .docx (or text with --text, '-' for stdin)")
    parser.add_argument("-o", "--output", help="Output .docx path")
    parser.add_argument("--report", help="Write a JSON summary report to this path")
    parser.add_argument("--text", action="store_true", help="Treat input as raw text, print redacted text")
    parser.add_argument("--model", default="en_core_web_lg", help="spaCy model name")
    parser.add_argument("--threshold", type=float, default=0.4, help="Detection confidence floor")
    parser.add_argument("--seed", type=int, default=1234, help="Faker seed for reproducible fakes")
    args = parser.parse_args()

    engine = _build_engine(args)
    if args.text:
        _run_text(args, engine)
    else:
        _run_docx(args, engine)


if __name__ == "__main__":
    main()
