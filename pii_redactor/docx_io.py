"""Read a .docx, redact its text in place, and write it back.

Design goals:

* **Preserve formatting.** We never rebuild paragraphs. We splice replacements
  into the individual ``<w:t>`` text nodes, so run-level bold/italic/size and
  paragraph styles survive. Entities that straddle several runs are handled.
* **Cover the whole document.** Body paragraphs, tables (including nested),
  and every header/footer are visited.
* **Leave no residue.** Hyperlink targets (``mailto:`` / ``tel:`` / URLs) live
  in ``.rels`` parts and document metadata lives in ``docProps/core.xml`` —
  both are scrubbed in a post-processing pass so a redacted email/phone cannot
  survive in a link target or the "author" field.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from collections import Counter
from typing import Dict, List, Tuple

from docx import Document
from docx.oxml.ns import qn

from .engine import RedactionEngine, Span

_WT = qn("w:t")
_WI = qn("w:instrText")  # Word field-code text (e.g. HYPERLINK "mailto:...")
_WP = qn("w:p")
_XML_SPACE = qn("xml:space")


# --------------------------------------------------------------------------- #
# Pass 1 — run-aware replacement over the visible <w:t> nodes
# --------------------------------------------------------------------------- #
def _redact_paragraph(p_elem, engine: RedactionEngine, counter: Counter) -> None:
    """Redact one <w:p> element in place across its <w:t> nodes."""
    nodes = list(p_elem.iter(_WT))
    if not nodes:
        return
    texts: List[str] = [n.text or "" for n in nodes]
    full = "".join(texts)
    if not full.strip():
        return

    spans: List[Span] = engine.detect(full)
    if not spans:
        return
    for s in spans:
        counter[s.entity_type] += 1

    # Apply right-to-left so earlier offsets stay valid.
    for span in sorted(spans, key=lambda s: -s.start):
        _splice(texts, span.start, span.end, span.replacement)

    _write_back(nodes, texts)


def _redact_instrtext(p_elem, engine: RedactionEngine, counter: Counter) -> None:
    """Redact PII embedded in field codes (HYPERLINK "mailto:..."/URLs).

    Field-code text lives in <w:instrText>, not <w:t>, so the visible-text pass
    never sees it. Each node is a self-contained instruction, so we redact it
    independently.
    """
    for node in p_elem.iter(_WI):
        original = node.text or ""
        if not original.strip():
            continue
        spans = engine.detect(original)
        if not spans:
            continue
        for s in spans:
            counter[s.entity_type] += 1
        out = original
        for s in sorted(spans, key=lambda s: -s.start):
            out = out[: s.start] + s.replacement + out[s.end :]
        node.text = out


# --------------------------------------------------------------------------- #
# Pass 2 — deterministic gazetteer sweep for names/orgs spaCy missed
# --------------------------------------------------------------------------- #
def _sweep_paragraph(p_elem, gazetteer, counter: Counter) -> None:
    for tag in (_WT, _WI):
        nodes = list(p_elem.iter(tag))
        if not nodes:
            continue
        texts = [n.text or "" for n in nodes]
        full = "".join(texts)
        if not full.strip():
            continue
        hits = gazetteer.find(full)
        if not hits:
            continue
        for _s, _e, _repl, entity_type in hits:
            counter[f"{entity_type}*"] += 1  # '*' marks a gazetteer catch
        for s, e, repl, _t in sorted(hits, key=lambda x: -x[0]):
            _splice(texts, s, e, repl)
        _write_back(nodes, texts)


def _write_back(nodes, texts: List[str]) -> None:
    for node, new_text in zip(nodes, texts):
        if (node.text or "") != new_text:
            node.text = new_text
            # Keep leading/trailing whitespace from being collapsed by Word.
            if new_text != new_text.strip():
                node.set(_XML_SPACE, "preserve")


def _splice(texts: List[str], start: int, end: int, replacement: str) -> None:
    """Replace the [start, end) slice of the concatenation of ``texts``.

    The whole replacement goes into the first overlapped node; the overlapped
    portions of any further nodes are removed.
    """
    pos = 0
    first = True
    for i, t in enumerate(texts):
        n_start, n_end = pos, pos + len(t)
        pos = n_end
        if n_end <= start or n_start >= end:
            continue
        local_s = max(start, n_start) - n_start
        local_e = min(end, n_end) - n_start
        insert = replacement if first else ""
        texts[i] = t[:local_s] + insert + t[local_e:]
        first = False


# --------------------------------------------------------------------------- #
# Gather every paragraph in the package
# --------------------------------------------------------------------------- #
def _iter_all_paragraph_elems(document):
    # Collect the distinct XML roots to walk. Header/footer parts are often
    # shared across sections, so we dedup at the *root* level using stable
    # object identity. We deliberately do NOT dedup individual <w:p> elements by
    # id(): lxml yields transient proxies whose id() is reused as they are freed
    # during lazy iteration, which would cause paragraphs to be silently skipped.
    roots = [document.element.body]

    for section in document.sections:
        for hf in (
            section.header,
            section.first_page_header,
            section.even_page_header,
            section.footer,
            section.first_page_footer,
            section.even_page_footer,
        ):
            if hf is None:
                continue
            root = hf._element
            if not any(root is r for r in roots):
                roots.append(root)

    for root in roots:
        # Each root contains each of its paragraphs exactly once.
        yield from root.iter(_WP)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def redact_docx(
    input_path: str, output_path: str, engine: RedactionEngine
) -> Dict[str, int]:
    """Redact ``input_path`` into ``output_path``. Returns per-type hit counts."""
    document = Document(input_path)
    counter: Counter = Counter()

    # Materialise the paragraph list once: it keeps every lxml proxy alive (so
    # id()s stay unique) and lets us walk the document twice.
    paragraphs = list(_iter_all_paragraph_elems(document))

    # Pass 1: statistical + regex detection on visible text and field codes.
    for p_elem in paragraphs:
        _redact_paragraph(p_elem, engine, counter)
        _redact_instrtext(p_elem, engine, counter)

    # Pass 2: sweep names/orgs that pass 1 confirmed but spaCy missed elsewhere.
    engine.gazetteer.finalize()
    if len(engine.gazetteer):
        for p_elem in paragraphs:
            _sweep_paragraph(p_elem, engine.gazetteer, counter)

    document.save(output_path)

    # Second pass over the raw package for link targets and metadata.
    rels_hits = _scrub_package(output_path, engine)
    for k, v in rels_hits.items():
        counter[k] += v

    return dict(counter)


# --------------------------------------------------------------------------- #
# Post-processing: scrub .rels link targets and docProps metadata
# --------------------------------------------------------------------------- #
# Match a whole <Relationship .../> element so we can inspect its attributes.
# Only *external* targets (hyperlinks: mailto:/tel:/http) may contain PII; the
# internal targets (media/imageN.jpeg, header1.xml, fontTable.xml, ...) are
# structural package paths and must NEVER be rewritten, or the .docx breaks.
_REL_RE = re.compile(r"<Relationship\b[^>]*/>")
_TARGET_ATTR_RE = re.compile(r'(Target=")([^"]*)(")')
_CORE_FIELDS_RE = re.compile(
    r"(<(?:dc:creator|cp:lastModifiedBy|dc:title|dc:subject)>)(.*?)(</)",
    re.DOTALL,
)


def _scrub_string(value: str, engine: RedactionEngine) -> Tuple[str, int]:
    redacted = engine.redact_text(value)
    return redacted, (1 if redacted != value else 0)


def _scrub_package(path: str, engine: RedactionEngine) -> Dict[str, int]:
    tmp = path + ".tmp"
    hits: Counter = Counter()

    with zipfile.ZipFile(path, "r") as zin:
        names = zin.namelist()
        data = {name: zin.read(name) for name in names}

    for name in names:
        if name.endswith(".rels"):
            text = data[name].decode("utf-8", "ignore")

            def repl_rel(rel_m):
                rel = rel_m.group(0)
                # Only external targets can hold PII (mailto:/tel:/http links).
                # Internal relationships have no TargetMode="External" and point
                # at package parts we must leave untouched.
                if 'TargetMode="External"' not in rel:
                    return rel

                def repl_target(m):
                    new_target, hit = _scrub_string(m.group(2), engine)
                    if hit:
                        hits["LINK_TARGET"] += 1
                    return m.group(1) + new_target + m.group(3)

                return _TARGET_ATTR_RE.sub(repl_target, rel)

            data[name] = _REL_RE.sub(repl_rel, text).encode("utf-8")

        elif name == "docProps/core.xml":
            text = data[name].decode("utf-8", "ignore")

            def repl_core(m):
                new_val, hit = _scrub_string(m.group(2), engine)
                if hit:
                    hits["METADATA"] += 1
                return m.group(1) + new_val + m.group(3)

            data[name] = _CORE_FIELDS_RE.sub(repl_core, text).encode("utf-8")

    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for name in names:
            zout.writestr(name, data[name])

    shutil.move(tmp, path)
    return dict(hits)
