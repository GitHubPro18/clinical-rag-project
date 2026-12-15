"""Verify candidate golden questions against the document text.

For every gold ref in eval/candidates.jsonl this checks that
  1. the verbatim `quote` really occurs in the document (punctuation/ligature/hyphenation-insensitive),
  2. the claimed `section` matches the section detected at the quote's position (warning only),
  3. every `also_doc_ids` document contains the quote too,
and for unanswerable items that every `verify_absent` term is absent from the whole corpus.

Coarse section vocabulary: PDFs -> Abstract | Methods | Results | Discussion (| Front matter);
FDA labels -> the openFDA key (boxed_warning, contraindications, warnings_and_cautions, ...).

Run:  python scripts/check_candidates.py [path]     (exit code 1 if any quote/absence check fails)
Promote verified items into eval/golden_set.jsonl yourself after reading them.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

from rag import config as C

HEAD = re.compile(
    r"^\s*(abstract|introduction|background|methods|patients and methods|materials and methods|"
    r"results|discussion|conclusions?)\s*$",
    re.I | re.M,
)
FDA_MARK = re.compile(r"^=== SECTION: (\w+) ===$", re.M)


def text_of(doc_id: str) -> str | None:
    p = C.TEXT_DIR / (doc_id.replace(":", "__").replace("/", "_").replace(" ", "_") + ".txt")
    return p.read_text(encoding="utf-8") if p.exists() else None


def alnum_map(text: str) -> tuple[str, list[int]]:
    """Lowercased alphanumerics only, plus the original index of each kept character."""
    out, idx = [], []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch):
            if c.isalnum():
                out.append(c.lower())
                idx.append(i)
    return "".join(out), idx


def find_quote(text: str, quote: str) -> int | None:
    t, idx = alnum_map(text)
    q, _ = alnum_map(quote)
    if not q:
        return None
    pos = t.find(q)
    return idx[pos] if pos >= 0 else None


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


def detect_section(doc_id: str, text: str, pos: int) -> str:
    if doc_id.startswith("fda:"):
        last = None
        for m in FDA_MARK.finditer(text):
            if m.start() <= pos:
                last = m.group(1)
        return last or "?"
    if doc_id.startswith("pubmed:"):
        return "?"
    heads = [(m.start(), m.group(1).lower()) for m in HEAD.finditer(text)]
    a = next((h for h in heads if h[1] == "abstract"), None)
    if a:
        after = [h for h in heads if h[0] > a[0]]
        end = next((h[0] for h in after if h[1] in ("introduction",)), None)
        if end is None:
            end = next((h[0] for h in after if "method" in h[1]), len(text))
        if a[0] <= pos < end:
            return "Abstract"
        if pos < a[0]:
            return "Front matter"
    last = None
    for h in heads:
        if h[0] <= pos:
            last = h[1]
    return coarse(last) if last else "Front matter"


def check_ref(g: dict, tag: str, status: list[str]) -> int:
    """Check one gold ref and, recursively, its alternatives. Returns the number of hard failures."""
    fails = 0
    text = text_of(g["doc_id"])
    if text is None:
        status.append(f"{tag}NO-TEXT({g['doc_id']})")
        return 1
    pos = find_quote(text, g.get("quote") or "")
    if pos is None:
        status.append(f"{tag}QUOTE-NOT-FOUND({g['doc_id']})")
        return 1
    det = detect_section(g["doc_id"], text, pos)
    claimed = g.get("section")
    wanted = claimed if isinstance(claimed, list) else [claimed]
    ok = None in wanted or det in wanted
    status.append(f"{tag}{g['doc_id']}:" + ("ok" if ok else f"SECTION?(claimed {claimed}, detected {det})"))
    for alt in g.get("also_doc_ids", []):
        at = text_of(alt)
        apos = find_quote(at, g["quote"]) if at is not None else None
        if apos is None:
            status.append(f"{tag}ALT-MISSING-QUOTE({alt})")
            fails += 1
            continue
        adet = detect_section(alt, at, apos)
        if adet != "?" and None not in wanted and adet not in wanted:
            status.append(f"{tag}SECTION?({alt}: claimed {claimed}, detected {adet})")
    for a in g.get("alt_refs", []):
        fails += check_ref(a, tag + "alt:", status)
    return fails


def main(path: Path) -> int:
    failures = 0
    corpus = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        status: list[str] = []
        for g in c.get("gold", []):
            failures += check_ref(g, "", status)
        if c.get("verify_absent"):
            if corpus is None:
                corpus = "\n".join(p.read_text(encoding="utf-8") for p in C.TEXT_DIR.glob("*.txt")).lower()
            for term in c["verify_absent"]:
                if term.lower() in corpus:
                    status.append(f"NOT-ABSENT({term})")
                    failures += 1
                else:
                    status.append(f"absent:{term}")
        print(f"{c['id']:8s} {c['qtype']:13s} {'; '.join(status) or '(no gold)'}")
    print(f"\n{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else C.EVAL_DIR / "candidates.jsonl"))
