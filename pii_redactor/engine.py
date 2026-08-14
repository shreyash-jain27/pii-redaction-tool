"""Detection + replacement engine.

Wraps a Presidio ``AnalyzerEngine`` (spaCy NER + regex + custom recognizers)
and turns its results into concrete, non-overlapping (start, end, replacement)
spans using the consistent :class:`FakeValueFactory`.

The engine works purely on plain strings and returns *input-coordinate* spans,
which lets the docx layer splice replacements back into the original runs
without disturbing formatting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider

from .fake_values import FakeValueFactory
from .gazetteer import Gazetteer
from .keeplist import should_keep
from .recognizers import custom_recognizers

# Entity types this tool detects and redacts. Note the deliberate absence of a
# generic DATE_TIME entity: a prospectus is saturated with legitimate dates, so
# only context-gated DATE_OF_BIRTH is redacted (see recognizers.py).
ENTITIES: Tuple[str, ...] = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "ORGANIZATION",
    "LOCATION",
    "IN_ADDRESS_PIN",
    "US_SSN",
    "CREDIT_CARD",
    "IP_ADDRESS",
    "IN_PAN",
    "DATE_OF_BIRTH",
    "URL",
)

# Minimum confidence to accept a detection. Recognizers assign their own score;
# this is the global floor applied by the analyzer.
DEFAULT_THRESHOLD = 0.4

# When two detections overlap, the one whose entity type appears earlier in this
# list wins ties. High-precision structured types beat fuzzy NER types.
_TYPE_PRIORITY = {
    "EMAIL_ADDRESS": 0,
    "CREDIT_CARD": 1,
    "US_SSN": 2,
    "IP_ADDRESS": 3,
    "IN_PAN": 4,
    "PHONE_NUMBER": 5,
    "DATE_OF_BIRTH": 6,
    "IN_ADDRESS_PIN": 7,
    "URL": 8,
    "PERSON": 9,
    "ORGANIZATION": 10,
    "LOCATION": 11,
}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    entity_type: str
    score: float
    text: str
    replacement: str


class RedactionEngine:
    def __init__(
        self,
        spacy_model: str = "en_core_web_lg",
        threshold: float = DEFAULT_THRESHOLD,
        entities: Sequence[str] = ENTITIES,
        seed: int = 1234,
    ) -> None:
        self.threshold = threshold
        self.entities = list(entities)
        self.faker = FakeValueFactory(seed=seed)
        # Names/orgs actually redacted, collected during the first pass so the
        # gazetteer second pass can catch missed (ALL-CAPS / split) occurrences.
        self.gazetteer = Gazetteer()

        nlp_engine = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": spacy_model}],
            }
        ).create_engine()

        registry = RecognizerRegistry()
        registry.load_predefined_recognizers(nlp_engine=nlp_engine)
        for rec in custom_recognizers():
            registry.add_recognizer(rec)

        self.analyzer = AnalyzerEngine(
            nlp_engine=nlp_engine,
            registry=registry,
            supported_languages=["en"],
        )

    # -- detection --------------------------------------------------------- #
    def detect(self, text: str) -> List[Span]:
        """Return non-overlapping spans with fake replacements, left to right."""
        if not text or not text.strip():
            return []
        results = self.analyzer.analyze(
            text=text,
            entities=self.entities,
            language="en",
            score_threshold=self.threshold,
        )
        kept = self._resolve_overlaps(results, text)
        spans: List[Span] = []
        for r in kept:
            original = text[r.start : r.end]
            # Domain keep-list: skip public bodies, laws, acronyms, geography.
            if should_keep(r.entity_type, original):
                continue
            replacement = self.faker.fake_for(r.entity_type, original)
            # Feed the gazetteer so the second pass can sweep missed variants.
            if r.entity_type in ("PERSON", "ORGANIZATION"):
                self.gazetteer.add(r.entity_type, original, replacement)
            spans.append(
                Span(
                    start=r.start,
                    end=r.end,
                    entity_type=r.entity_type,
                    score=r.score,
                    text=original,
                    replacement=replacement,
                )
            )
        spans.sort(key=lambda s: s.start)
        return spans

    def redact_text(self, text: str) -> str:
        """Return ``text`` with every detected span replaced by its fake value."""
        spans = self.detect(text)
        out = text
        for s in sorted(spans, key=lambda s: -s.start):
            out = out[: s.start] + s.replacement + out[s.end :]
        return out

    # -- overlap resolution ------------------------------------------------ #
    @staticmethod
    def _resolve_overlaps(results, text: str):
        """Greedily keep the strongest, longest, highest-priority spans.

        Presidio can return overlapping detections (e.g. PERSON inside an
        ORGANIZATION). We sort by score, then length, then type priority, and
        accept a result only if it does not overlap an already-accepted one.
        """

        def sort_key(r):
            return (
                -round(r.score, 3),
                -(r.end - r.start),
                _TYPE_PRIORITY.get(r.entity_type, 99),
            )

        accepted = []
        taken: List[Tuple[int, int]] = []
        for r in sorted(results, key=sort_key):
            if any(r.start < e and s < r.end for s, e in taken):
                continue
            accepted.append(r)
            taken.append((r.start, r.end))
        return accepted

    # -- reporting --------------------------------------------------------- #
    def entity_counts(self, spans: Sequence[Span]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for s in spans:
            counts[s.entity_type] = counts.get(s.entity_type, 0) + 1
        return counts
