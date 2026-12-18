"""Inspect and verify the token chunks over the real corpus.

Checks:
  1. Ids: doc ids match the files, chunk ids are "<doc_id>#<idx>", indices run 0..n-1.
  2. Offsets: every chunk text is the exact slice of its document at [start, end).
  3. Token windows: full chunks hold exactly `size` tokens and neighbours share exactly `overlap`.
  4. Coverage: every document token lies in some chunk.
  5. Sections: label equals the section detected at the chunk start (sampled, independent code path).
  6. Gold quotes: each quote (primary refs and nested alt_refs) lies entirely inside one chunk.

Run:  python scripts/inspect_chunks.py [size] [overlap] [--dump coverage.json]
"""

from __future__ import annotations

import json
import sys
import unicodedata
from collections import Counter, defaultdict

from rag import config as C
from rag.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE
from rag.embed import BgeSmallEmbedder
from rag.eval.schema import GoldRef, load_gold
from rag.ingest import chunk_document, doc_id_from_stem, iter_documents
from rag.sections import detect_section

sys.stdout.reconfigure(encoding="utf-8")


def alnum(text: str) -> str:
    """Same normalisation as the checker: NFKC, lowercase, letters and digits only."""
    out = []
    for ch in text:
        for c in unicodedata.normalize("NFKC", ch):
            if c.isalnum():
                out.append(c.lower())
    return "".join(out)


def walk_refs(ref: GoldRef, key: str):
    """Yield (key, ref) for a gold ref and, recursively, for its alt_refs."""
    yield key, ref
    for j, alt in enumerate(ref.alt_refs):
        yield from walk_refs(alt, f"{key}.a{j}")


def count_inside(offsets, start: int, end: int) -> int:
    return sum(1 for s, e in offsets if s >= start and e <= end)


def main(size: int, overlap: int, dump: str | None) -> int:
    embedder = BgeSmallEmbedder()
    problems: list[str] = []
    all_chunks = []
    offsets_by_doc = {}
    texts = {}
    for doc_id, text in iter_documents():
        offsets_by_doc[doc_id] = embedder.token_offsets(text)
        texts[doc_id] = text
        all_chunks.extend(chunk_document(doc_id, text, embedder.token_offsets, size, overlap))

    print(f"window={size} tokens, overlap={overlap} tokens")
    print(f"documents: {len(texts)}   chunks: {len(all_chunks)}")
    by_type = Counter(c.doc_id.split(":")[0] for c in all_chunks)
    docs_by_type = Counter(d.split(":")[0] for d in texts)
    for t in sorted(docs_by_type):
        print(f"  {t:8s} docs={docs_by_type[t]:4d}  chunks={by_type[t]:6d}")

    # 1. ids
    stems = {doc_id_from_stem(p.stem) for p in C.TEXT_DIR.glob("*.txt")}
    if stems != set(texts):
        problems.append("document ids differ from file names")
    by_doc = defaultdict(list)
    for c in all_chunks:
        by_doc[c.doc_id].append(c)
    for doc_id in texts:
        if not by_doc[doc_id]:
            problems.append(f"{doc_id}: no chunks")
            continue
        for i, c in enumerate(by_doc[doc_id]):
            if c.chunk_idx != i or c.chunk_id != f"{doc_id}#{i}":
                problems.append(f"{doc_id}: bad chunk id/index at {i}")
                break
    print(f"1. ids and indices:        {'ok' if not problems else 'PROBLEMS'}")

    # 2. offsets are exact slices of the source file
    bad = sum(1 for c in all_chunks if texts[c.doc_id][c.start : c.end] != c.text)
    if bad:
        problems.append(f"{bad} chunks are not exact slices of their document")
    print(f"2. exact source slices:    {'ok' if not bad else f'{bad} BAD'}")

    # 3. token windows (counted from the document's own token offsets, not from the chunker)
    bad_size = bad_overlap = 0
    for doc_id, chunks in by_doc.items():
        offs = offsets_by_doc[doc_id]
        for i, c in enumerate(chunks):
            n = count_inside(offs, c.start, c.end)
            if i < len(chunks) - 1 and n != size:
                bad_size += 1
            if i == len(chunks) - 1 and not 0 < n <= size:
                bad_size += 1
            if i + 1 < len(chunks):
                shared = count_inside(offs, chunks[i + 1].start, c.end)
                if shared != overlap:
                    bad_overlap += 1
    if bad_size or bad_overlap:
        problems.append(f"token windows: {bad_size} wrong sizes, {bad_overlap} wrong overlaps")
    print(f"3. token windows:          {'ok' if not (bad_size or bad_overlap) else 'BAD'} "
          f"(wrong size {bad_size}, wrong overlap {bad_overlap})")

    # 4. every token is in some chunk
    uncovered = 0
    for doc_id, chunks in by_doc.items():
        spans = [(c.start, c.end) for c in chunks]
        j = 0
        for s, e in offsets_by_doc[doc_id]:
            while j < len(spans) and spans[j][1] < e:
                j += 1
            if j == len(spans) or spans[j][0] > s:
                uncovered += 1
    if uncovered:
        problems.append(f"{uncovered} tokens are in no chunk")
    print(f"4. token coverage:         {'ok' if not uncovered else f'{uncovered} MISSING'}")

    # 5. section labels re-derived with the slower detector on a sample
    sample = all_chunks[::40]
    mism = [c.chunk_id for c in sample if detect_section(c.doc_id, texts[c.doc_id], c.start) != c.section]
    if mism:
        problems.append(f"section mismatches: {mism[:5]}")
    print(f"5. section labels:         {'ok' if not mism else 'BAD'} ({len(sample)} sampled)")
    sections = Counter(c.section for c in all_chunks)
    print("   most common labels:", ", ".join(f"{s}={n}" for s, n in sections.most_common(6)))

    # chunk length by words and tokens (for orientation)
    tok_len = embedder.token_lengths([c.text for c in all_chunks])
    ordered = sorted(tok_len)
    print(f"   model tokens per chunk (incl. [CLS]/[SEP]): min {ordered[0]}, median "
          f"{ordered[len(ordered) // 2]}, p99 {ordered[int(0.99 * len(ordered))]}, max {ordered[-1]}")
    over = sum(1 for n in tok_len if n > 512)
    if over:
        problems.append(f"{over} chunks over 512 tokens")
    mid_word = sum(
        1 for c in all_chunks if c.start > 0 and texts[c.doc_id][c.start - 1].isalnum()
        and texts[c.doc_id][c.start].isalnum()
    )
    print(f"   chunks that start in the middle of a word: {mid_word} ({100 * mid_word / len(all_chunks):.1f}%)")

    # 6. gold quotes, primary refs and alt_refs
    chunk_norm = {d: [alnum(c.text) for c in cs] for d, cs in by_doc.items()}
    result: dict[str, str] = {}
    for item in load_gold(C.GOLD_PATH):
        for i, g in enumerate(item.gold):
            for key, ref in walk_refs(g, f"{item.id}:g{i}"):
                q = alnum(ref.quote or "")
                if not q:
                    result[key] = "no_quote"
                elif ref.doc_id not in chunk_norm:
                    result[key] = "no_doc"
                else:
                    result[key] = "covered" if any(q in t for t in chunk_norm[ref.doc_id]) else "uncovered"
    counts = Counter(result.values())
    primary = sum(1 for k in result if ".a" not in k)
    print(f"6. gold quotes in one chunk: {counts['covered']}/{len(result)} "
          f"({primary} primary + {len(result) - primary} alt_refs); {dict(counts)}")
    for k, v in result.items():
        if v != "covered":
            problems.append(f"gold ref {k}: {v}")
    if dump:
        with open(dump, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)

    print("\nALL CHECKS PASSED" if not problems else "\nPROBLEMS:\n  " + "\n  ".join(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    dump = None
    if "--dump" in args:
        k = args.index("--dump")
        dump = args[k + 1]
        del args[k : k + 2]
    size = int(args[0]) if len(args) > 0 else DEFAULT_SIZE
    overlap = int(args[1]) if len(args) > 1 else DEFAULT_OVERLAP
    raise SystemExit(main(size, overlap, dump))
