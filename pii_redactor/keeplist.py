"""Domain keep-list: named entities that must NOT be redacted.

A Red Herring Prospectus is saturated with named entities that spaCy will happily
tag as ORG / PERSON / GPE but that are **not** sensitive PII:

* public regulators, exchanges and depositories (SEBI, NSE, BSE, RBI, NSDL ...),
* statutes and regulations (the Companies Act, SEBI ICDR Regulations ...),
* generic finance / legal acronyms (IPO, QIB, BRLM, PAN, NAV, EBITDA ...),
* broad geography that appears in ordinary legal prose ("India", "Maharashtra").

Redacting these would gut precision and make the document unreadable, without
protecting anyone's privacy. The scope we DO redact is the issuer, the
individuals involved (promoters, directors, officers, bankers, auditors,
lawyers) and their contact details and specific addresses.

The keep-list is matched case-insensitively on the normalised entity text.
"""

from __future__ import annotations

import re

# Regulators, exchanges, depositories, government bodies, courts.
_BODIES = {
    "sebi", "rbi", "roc", "mca", "irdai", "nse", "bse", "nsdl", "cdsl",
    "scores", "cci", "nclt", "nclat", "sat", "itat", "cbdt", "dpiit", "fipb",
    "rbi", "gst council", "government of india", "reserve bank of india",
    "securities and exchange board of india", "stock exchanges", "stock exchange",
    "national stock exchange", "bombay stock exchange", "registrar of companies",
    "ministry of corporate affairs", "income tax department", "gst", "epfo",
    "national securities depository limited", "central depository services",
}

# Statutes and regulations.
_LAWS = {
    "companies act", "companies act, 2013", "sebi icdr regulations",
    "icdr regulations", "icdr", "income tax act", "income-tax act",
    "income tax act, 1961", "fema", "scra", "scrr", "depositories act",
    "sebi act", "sebi listing regulations", "lodr", "takeover regulations",
    "sebi takeover regulations", "companies act 2013", "gst act",
    "foreign exchange management act", "insolvency and bankruptcy code",
}

# Generic finance / legal / market acronyms (never a person or a private firm).
_ACRONYMS = {
    "ipo", "rhp", "drhp", "pan", "tan", "cin", "gstin", "dob", "nav", "eps",
    "pe", "roe", "roce", "ebitda", "ebit", "pat", "cagr", "qib", "qibs", "nii",
    "niis", "rii", "riis", "asba", "upi", "brlm", "brlms", "rta", "dp", "id",
    "kmp", "huf", "llp", "nri", "fpi", "fii", "aif", "mf", "nbfc", "tds", "tcs",
    "esop", "agm", "egm", "csr", "md", "ceo", "cfo", "coo", "cto", "cs", "usd",
    "inr", "rs", "isin", "waca", "p/e", "p/b", "y-o-y", "yoy", "fy", "h1", "h2",
    "q1", "q2", "q3", "q4", "gaap", "ind as", "ifrs", "sme", "oem", "b2b", "b2c",
    "capex", "opex", "gmv", "arr", "kpi", "faq", "url", "pdf", "no", "ltd",
    "pvt", "inc", "corp",
}

# Broad geography kept because it appears constantly in ordinary legal prose.
_GEO = {
    "india", "indian", "bharat", "maharashtra", "pune", "mumbai", "delhi",
    "new delhi", "bengaluru", "bangalore", "chennai", "kolkata", "hyderabad",
    "gujarat", "karnataka", "tamil nadu", "west bengal", "uttar pradesh",
    "rajasthan", "kerala", "punjab", "haryana", "telangana", "asia", "europe",
    "united states", "usa", "us", "uk", "united kingdom", "china", "singapore",
}

# Misc headings / units / month names that NER sometimes mislabels.
_MISC = {
    "equity shares", "equity share", "offer", "the offer", "the company",
    "our company", "board", "the board", "promoter", "promoters", "director",
    "directors", "million", "billion", "crore", "lakh", "lakhs", "crores",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday",
}

KEEP: frozenset = frozenset(_BODIES | _LAWS | _ACRONYMS | _GEO | _MISC)

# Public / regulatory / infrastructure domains that are not sensitive PII.
_PUBLIC_DOMAINS = (
    "sebi.gov.in", "bseindia.com", "nseindia.com", "mca.gov.in", "rbi.org.in",
    "cdslindia.com", "nsdl.co.in", "nsdl.com", "gov.in", "nic.in",
    "watchoutinvestors.com", "investor.sebi.gov.in", "scores.gov.in",
    "epfindia.gov.in", "incometax.gov.in", "mufg.com",
)


def _normalise(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().lower().strip(".,;:")


def should_keep(entity_type: str, text: str) -> bool:
    """Return True if this detection should be preserved (not redacted).

    Rules (only applied to the fuzzy NER types PERSON / ORGANIZATION / LOCATION;
    structured types like EMAIL_ADDRESS are always redacted):

    1. Exact keep-list hit on the normalised text.
    2. Any single keep-list token that IS the whole span (e.g. just "India").
    3. Pure punctuation / digits, or a single very short lowercase word.
    """
    if entity_type == "URL":
        low = text.lower()
        return any(dom in low for dom in _PUBLIC_DOMAINS)

    if entity_type not in ("PERSON", "ORGANIZATION", "LOCATION"):
        return False

    norm = _normalise(text)
    if not norm:
        return True
    if norm in KEEP:
        return True
    # Strip a leading article/title that NER sometimes swallows.
    stripped = re.sub(r"^(the|our|mr|mrs|ms|dr|shri|smt)\.?\s+", "", norm)
    if stripped in KEEP:
        return True
    # A short all-acronym token that is a known non-PII acronym.
    if norm.replace(".", "") in _ACRONYMS:
        return True
    # No letters at all -> not a name/org/place.
    if not re.search(r"[a-z]", norm):
        return True
    return False
