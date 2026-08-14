"""Second-pass gazetteer sweep.

spaCy misses PII that is hard for a statistical NER model:

* names in ALL CAPS ("KUSHAL SUBBAYYA HEGDE" on the cover / in headings),
* names split across runs by stray whitespace ("Sarthak      Malvadkar"),
* the Nth repeat of a name in a table cell the model didn't tag.

But a name the model *did* catch somewhere is known to be PII. So after the
first pass we collect every PERSON / ORGANIZATION string that was redacted,
build a gazetteer of those exact strings (and their first/last name tokens),
and sweep the whole document again with plain, case-insensitive,
whitespace-flexible matching. Replacements reuse the same fake values, so a
missed "HEGDE" becomes the same fictional surname as the "Kushal Hegde" that
was caught in the body — the document stays internally consistent.

This lifts recall on names without touching precision on ordinary prose,
because only strings already confirmed as PII are swept.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

# Tokens too generic to sweep on their own (would cause false positives).
_TOKEN_STOP = {
    "limited", "ltd", "private", "pvt", "company", "trust", "family", "india",
    "the", "and", "of", "for", "our", "bank", "capital", "finance", "services",
    "securities", "industrial", "park", "international", "global", "group",
}


class Gazetteer:
    def __init__(self) -> None:
        # normalised original -> (replacement, entity_type)
        self._entries: Dict[str, Tuple[str, str]] = {}
        self._compiled: List[Tuple[re.Pattern, str, str]] = []

    # -- build ------------------------------------------------------------- #
    def add(self, entity_type: str, original: str, replacement: str) -> None:
        """Register a full name/org and, for people, its first/last tokens."""
        self._register(original, replacement, entity_type)

        if entity_type == "PERSON":
            o_tokens = [t for t in re.split(r"\s+", original.strip()) if t]
            r_tokens = [t for t in re.split(r"\s+", replacement.strip()) if t]
            if len(o_tokens) >= 2 and r_tokens:
                # Map first->first and last->last so "HEGDE" and "Kushal"
                # inherit the corresponding token of the fake name.
                pairs = [(o_tokens[0], r_tokens[0]), (o_tokens[-1], r_tokens[-1])]
                for o_tok, r_tok in pairs:
                    if len(o_tok) >= 4 and o_tok.lower() not in _TOKEN_STOP:
                        self._register(o_tok, r_tok, entity_type)

    def _register(self, original: str, replacement: str, entity_type: str) -> None:
        norm = re.sub(r"\s+", " ", original.strip()).lower()
        if len(norm) < 4:
            return
        # Keep the longest replacement mapping for a given key (stable enough).
        self._entries.setdefault(norm, (replacement, entity_type))

    def finalize(self) -> None:
        """Compile patterns, longest original first so full names beat tokens."""
        self._compiled = []
        for norm in sorted(self._entries, key=len, reverse=True):
            replacement, entity_type = self._entries[norm]
            # Whitespace in the original may appear as any run of whitespace.
            parts = [re.escape(p) for p in norm.split(" ")]
            pattern = r"\b" + r"\s+".join(parts) + r"\b"
            self._compiled.append(
                (re.compile(pattern, re.IGNORECASE), replacement, entity_type)
            )

    # -- apply ------------------------------------------------------------- #
    def find(self, text: str) -> List[Tuple[int, int, str, str]]:
        """Return non-overlapping (start, end, replacement, entity_type) spans."""
        spans: List[Tuple[int, int, str, str]] = []
        taken: List[Tuple[int, int]] = []
        for regex, replacement, entity_type in self._compiled:
            for m in regex.finditer(text):
                s, e = m.start(), m.end()
                if any(s < te and ts < e for ts, te in taken):
                    continue
                taken.append((s, e))
                spans.append((s, e, replacement, entity_type))
        spans.sort(key=lambda x: x[0])
        return spans

    def __len__(self) -> int:
        return len(self._entries)
