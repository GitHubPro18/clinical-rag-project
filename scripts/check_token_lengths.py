"""Measure the embedder token length of every chunk (special tokens included).

Usage: python scripts/check_token_lengths.py [size] [overlap]
Exit code 1 if any chunk is longer than the model's limit, so nothing is indexed silently
after truncation.
"""

from __future__ import annotations

import statistics
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")

from rag.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE  # noqa: E402
from rag.embed import MAX_TOKENS, BgeSmallEmbedder  # noqa: E402
from rag.ingest import chunk_corpus  # noqa: E402


def main() -> int:
    size = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SIZE
    overlap = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OVERLAP

    print("Loading embedder and tokenizer ...")
    embedder = BgeSmallEmbedder()
    chunks = chunk_corpus(embedder.token_offsets, size=size, overlap=overlap)
    lengths = embedder.token_lengths([c.text for c in chunks])

    over = [(c, n) for c, n in zip(chunks, lengths) if n > MAX_TOKENS]
    ordered = sorted(lengths)

    def pct(p: float) -> int:
        return ordered[min(len(ordered) - 1, int(p * len(ordered)))]

    print(f"Window: {size} tokens, overlap {overlap} tokens. Chunks: {len(chunks)}")
    print(f"Tokens  min {ordered[0]}  median {statistics.median(ordered):.0f}  "
          f"mean {statistics.fmean(ordered):.1f}  p90 {pct(0.90)}  p99 {pct(0.99)}  "
          f"max {ordered[-1]}")
    print(f"Limit {MAX_TOKENS} (incl. [CLS]/[SEP]). Over limit: {len(over)}")

    buckets = Counter(min(n // 64, 8) for n in lengths)
    print("Histogram (bucket = tokens // 64):")
    for b in sorted(buckets):
        label = f"{b * 64}-{b * 64 + 63}" if b < 8 else "512+"
        print(f"  {label:>8}: {buckets[b]}")

    if over:
        print("Chunks over the limit (first 10):")
        for c, n in over[:10]:
            print(f"  {c.chunk_id}  {n} tokens")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
