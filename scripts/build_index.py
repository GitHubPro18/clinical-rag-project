"""Build the Chroma index from data/processed/text/.

Usage: python scripts/build_index.py [size] [overlap]

size and overlap are in embedder tokens. Refuses to index if any chunk is longer than the
embedder's token limit ([CLS] and [SEP] included), because the model would silently truncate it.
Run scripts/check_token_lengths.py to see the numbers.
"""

from __future__ import annotations

import sys
import time

sys.stdout.reconfigure(encoding="utf-8")

from rag.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE  # noqa: E402
from rag.embed import BgeSmallEmbedder  # noqa: E402
from rag.index import INDEX_DIR, ChunkTooLongError, build_index  # noqa: E402
from rag.ingest import chunk_corpus  # noqa: E402


def main() -> int:
    size = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SIZE
    overlap = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OVERLAP

    embedder = BgeSmallEmbedder()
    chunks = chunk_corpus(embedder.token_offsets, size=size, overlap=overlap)
    print(f"Chunks: {len(chunks)} (window {size} tokens, overlap {overlap} tokens)")

    t0 = time.time()
    try:
        count = build_index(
            chunks,
            embedder,
            chunk_size_tokens=size,
            chunk_overlap_tokens=overlap,
            path=INDEX_DIR,
        )
    except ChunkTooLongError as e:
        print(f"STOP: {e}\nNothing was indexed.")
        return 1
    print(f"Indexed {count} chunks into {INDEX_DIR} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
