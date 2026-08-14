"""Custom Presidio recognizers.

The built-in Presidio recognizers already cover EMAIL_ADDRESS, PHONE_NUMBER,
IP_ADDRESS, CREDIT_CARD and US_SSN with good precision (phone numbers are
validated with the `phonenumbers` library; credit cards use a Luhn check).

This module adds the entity types those recognizers do *not* cover well for an
Indian Red Herring Prospectus:

* ``ORGANIZATION`` – company names, read from the spaCy ORG entities that
  Presidio has already computed (exposed via ``nlp_artifacts``). Presidio's
  default ``SpacyRecognizer`` deliberately drops ORG, so we re-add it.
* ``IN_PAN`` – Indian Permanent Account Number (the local analogue of an SSN).
* ``DATE_OF_BIRTH`` – a *context-gated* date recognizer. A prospectus is full
  of dates (issue dates, financial-year ends, certificate dates); blindly
  redacting every date destroys precision, so we only fire when a birth-date
  cue ("date of birth", "born on", "DOB") sits next to the date.
* ``IN_ADDRESS_PIN`` – a 6-digit Indian PIN code, gated on address context, used
  as an anchor for postal addresses.
"""

from __future__ import annotations

import re
from typing import List

from presidio_analyzer import (
    EntityRecognizer,
    LocalRecognizer,
    Pattern,
    PatternRecognizer,
    RecognizerResult,
)
from presidio_analyzer.nlp_engine import NlpArtifacts


# --------------------------------------------------------------------------- #
# ORGANIZATION – harvested from spaCy's ORG entities
# --------------------------------------------------------------------------- #
class OrganizationRecognizer(EntityRecognizer):
    """Emit ORGANIZATION results from spaCy's ORG entities.

    Presidio computes the spaCy document once and hands the entities to every
    recognizer via ``nlp_artifacts``; we simply surface the ORG spans that the
    default pipeline throws away.
    """

    ENTITY = "ORGANIZATION"
    # spaCy labels that denote an organisation / named product / facility.
    SPACY_LABELS = {"ORG", "FAC"}

    def __init__(self, supported_language: str = "en") -> None:
        super().__init__(
            supported_entities=[self.ENTITY],
            name="OrganizationRecognizer",
            supported_language=supported_language,
        )

    def load(self) -> None:  # nothing to load; state lives in nlp_artifacts
        return None

    def analyze(
        self, text: str, entities: List[str], nlp_artifacts: NlpArtifacts = None
    ) -> List[RecognizerResult]:
        results: List[RecognizerResult] = []
        if self.ENTITY not in entities or nlp_artifacts is None:
            return results
        for ent in nlp_artifacts.entities:
            if ent.label_ in self.SPACY_LABELS:
                results.append(
                    RecognizerResult(
                        entity_type=self.ENTITY,
                        start=ent.start_char,
                        end=ent.end_char,
                        score=0.85,
                        analysis_explanation=None,
                        recognition_metadata={
                            RecognizerResult.RECOGNIZER_NAME_KEY: self.name,
                            RecognizerResult.RECOGNIZER_IDENTIFIER_KEY: self.id,
                        },
                    )
                )
        return results


# --------------------------------------------------------------------------- #
# IN_PAN – Indian Permanent Account Number  (e.g. ABCDE1234F)
# --------------------------------------------------------------------------- #
class InPanRecognizer(PatternRecognizer):
    PATTERNS = [
        Pattern(
            name="in_pan",
            # 5 letters, 4 digits, 1 letter. 4th letter encodes holder type.
            regex=r"\b[A-Z]{3}[ABCFGHLJPTK][A-Z]\d{4}[A-Z]\b",
            score=0.85,
        )
    ]
    CONTEXT = ["pan", "permanent account number", "income tax"]

    def __init__(self) -> None:
        super().__init__(
            supported_entity="IN_PAN",
            patterns=self.PATTERNS,
            context=self.CONTEXT,
        )


# --------------------------------------------------------------------------- #
# DATE_OF_BIRTH – date, but only when a birth cue is nearby
# --------------------------------------------------------------------------- #
class DateOfBirthRecognizer(EntityRecognizer):
    """Match a date, but only when a birth-date cue sits just before it.

    A prospectus is full of legitimate dates (issue dates, financial-year ends,
    certificate dates); redacting them all would destroy precision. So we scan
    for a cue ("date of birth", "DOB", "born on") and redact ONLY the date that
    follows within a short window — the cue words themselves are left in place.
    """

    ENTITY = "DATE_OF_BIRTH"
    _CUE = r"(?:date\s+of\s+birth|d\.?o\.?b\.?|born(?:\s+on)?)"
    _DATE = (
        r"(?:\d{1,2}[\s./-]+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
        r"[a-z]*[\s./,-]+\d{2,4}"
        r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
        r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s*\d{2,4})"
    )
    # cue, then up to ~10 chars of filler ("is", ":", "on"), then the date group.
    _RE = re.compile(rf"{_CUE}[\s:.\-]*(?:is|on|was|of|the)?[\s:.\-]*({_DATE})", re.I)

    def __init__(self, supported_language: str = "en") -> None:
        super().__init__(
            supported_entities=[self.ENTITY],
            name="DateOfBirthRecognizer",
            supported_language=supported_language,
        )

    def load(self) -> None:
        return None

    def analyze(self, text, entities, nlp_artifacts=None):
        results: List[RecognizerResult] = []
        if self.ENTITY not in entities:
            return results
        for m in self._RE.finditer(text):
            results.append(
                RecognizerResult(
                    entity_type=self.ENTITY,
                    start=m.start(1),  # only the date, not the cue words
                    end=m.end(1),
                    score=0.9,
                )
            )
        return results


# --------------------------------------------------------------------------- #
# IN_ADDRESS_PIN – 6-digit Indian PIN code, gated on address context
# --------------------------------------------------------------------------- #
class InPinCodeRecognizer(PatternRecognizer):
    PATTERNS = [
        Pattern(
            name="in_pin",
            # PIN codes never start with 0; optional single space after 3 digits.
            regex=r"\b[1-9]\d{2}\s?\d{3}\b",
            score=0.3,  # low on its own; context words lift it over threshold
        )
    ]
    CONTEXT = [
        "office", "address", "road", "street", "village", "taluka",
        "district", "pune", "mumbai", "maharashtra", "india", "floor", "tower",
    ]

    def __init__(self) -> None:
        super().__init__(
            supported_entity="IN_ADDRESS_PIN",
            patterns=self.PATTERNS,
            context=self.CONTEXT,
        )


# --------------------------------------------------------------------------- #
# US_SSN – 9-digit Social Security Number in AAA-GG-SSSS form.
#
# Presidio ships a built-in US_SSN recognizer, but its availability/behaviour
# varies across versions (in this environment it returns nothing for a plain
# ``123-45-6789``). Since SSN detection is an explicit requirement, we add our
# own high-precision recognizer rather than depend on the built-in. The dashed
# format is specific enough to fire on its own; a nearby "SSN" cue lifts the
# score further. We deliberately do NOT match bare 9-digit runs, which collide
# with Indian phone numbers and account/folio numbers.
# --------------------------------------------------------------------------- #
class UsSocialSecurityRecognizer(PatternRecognizer):
    PATTERNS = [
        Pattern(name="ssn_dashed", regex=r"\b\d{3}-\d{2}-\d{4}\b", score=0.6),
        Pattern(name="ssn_spaced", regex=r"\b\d{3}\s\d{2}\s\d{4}\b", score=0.5),
    ]
    CONTEXT = ["ssn", "social security", "social security number"]

    def __init__(self) -> None:
        super().__init__(
            supported_entity="US_SSN",
            patterns=self.PATTERNS,
            context=self.CONTEXT,
        )


# --------------------------------------------------------------------------- #
# URL – web addresses (the issuer's own site is identifying); public /
# regulatory domains are excluded downstream by the keep-list.
#
# NB: the class is named ``IssuerUrlRecognizer`` (not ``UrlRecognizer``) on
# purpose — Presidio's predefined-recognizer loader discovers recognizer classes
# by name, and a class literally named ``UrlRecognizer`` in this process shadows
# Presidio's built-in one, intermittently breaking engine construction.
# --------------------------------------------------------------------------- #
class IssuerUrlRecognizer(PatternRecognizer):
    PATTERNS = [
        Pattern(
            name="url",
            regex=r"\b(?:https?://|www\.)[A-Za-z0-9.\-]+\.[A-Za-z]{2,}(?:/[^\s\"<>]*)?",
            score=0.6,
        ),
        Pattern(
            name="bare_domain",
            regex=r"\b(?:[A-Za-z0-9\-]+\.)+(?:com|net|org|in|co\.in|gov\.in|io)\b",
            score=0.45,
        ),
    ]

    def __init__(self) -> None:
        super().__init__(supported_entity="URL", patterns=self.PATTERNS)


def custom_recognizers() -> List[LocalRecognizer]:
    """Return the list of custom recognizers to register on the analyzer."""
    return [
        OrganizationRecognizer(),
        InPanRecognizer(),
        DateOfBirthRecognizer(),
        InPinCodeRecognizer(),
        UsSocialSecurityRecognizer(),
        IssuerUrlRecognizer(),
    ]
