"""Section labels for a position in a document's text.

One detector is shared by the golden-set checker (gold labels) and the chunker (chunk labels).
If the two disagreed, a correct chunk could be scored as a miss, so both must use this module.

Vocabulary:
  PDFs    -> Abstract | Methods | Results | Discussion | Introduction (| Front matter)
  FDA     -> the openFDA key from the "=== SECTION: key ===" marker (boxed_warning, ...)
  PubMed  -> "?" (the XML has no usable section headings in the text export)
  nothing found -> "?" for FDA, "Front matter" for PDFs
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Callable

HEAD = re.compile(
    r"^\s*(abstract|introduction|background|methods|patients and methods|materials and methods|"
    r"results|discussion|conclusions?)\s*$",
    re.I | re.M,
)
FDA_MARK = re.compile(r"^=== SECTION: (\w+) ===$", re.M)


def coarse(name: str) -> str:
    n = name.lower()
    if "method" in n:
        return "Methods"
    if n in ("results",):
        return "Results"
    if n in ("discussion", "conclusion", "conclusions"):
        return "Discussion"
    if n in ("introduction", "background"):
        return "Introduction"
    return "Abstract"


def make_locator(doc_id: str, text: str) -> Callable[[int], str]:
    """Precompute the headings of one document once, then return pos -> section label.

    Calling this per chunk (instead of rescanning the text each time) keeps chunking fast on
    the 8 MB of FDA label text.
    """
    if doc_id.startswith("fda:"):
        marks = [(m.start(), m.group(1)) for m in FDA_MARK.finditer(text)]
        starts = [p for p, _ in marks]

        def fda_at(pos: int) -> str:
            i = bisect_right(starts, pos)
            return marks[i - 1][1] if i else "?"

        return fda_at

    if doc_id.startswith("pubmed:"):
        return lambda pos: "?"

    heads = [(m.start(), m.group(1).lower()) for m in HEAD.finditer(text)]
    abstract = next((h for h in heads if h[1] == "abstract"), None)
    abs_span: tuple[int, int] | None = None
    if abstract:
        after = [h for h in heads if h[0] > abstract[0]]
        end = next((h[0] for h in after if h[1] == "introduction"), None)
        if end is None:
            end = next((h[0] for h in after if "method" in h[1]), len(text))
        abs_span = (abstract[0], end)

    head_starts = [p for p, _ in heads]

    def pdf_at(pos: int) -> str:
        if abs_span is not None:
            a, b = abs_span
            if a <= pos < b:
                return "Abstract"
            if pos < a:
                return "Front matter"
        i = bisect_right(head_starts, pos)
        return coarse(heads[i - 1][1]) if i else "Front matter"

    return pdf_at


def detect_section(doc_id: str, text: str, pos: int) -> str:
    """Convenience wrapper for one position. Use make_locator when labelling many positions."""
    return make_locator(doc_id, text)(pos)
