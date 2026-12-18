"""Read the converted text files and cut them into chunks with section labels.

Each file in data/processed/text/ is one document. Its doc_id comes from the file name:
  pdf__NCT04256421.txt  -> pdf:NCT04256421
  fda__docetaxel.txt    -> fda:docetaxel
  pubmed__NCT..._....txt -> pubmed:NCT..._...
The same ids are used in the golden set, so a chunk can be matched to a gold reference.

Chunks are windows of embedder tokens (see src/rag/chunking.py); `token_offsets` is the embedder's
tokenizer, passed in so tests can use a fake one.

Each chunk gets the section of the position where it starts (see src/rag/sections.py).
A chunk that spans a section boundary is labelled with the section it starts in. That is a
known limit of the naive baseline and is part of what Stage 2 measures.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from rag import config as C
from rag.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE, TokenOffsets, window_spans
from rag.sections import make_locator


@dataclass(frozen=True)
class Chunk:
    chunk_id: str      # "<doc_id>#<chunk_idx>"
    doc_id: str
    section: str
    chunk_idx: int
    start: int         # character offset in the document text
    end: int
    text: str


def doc_id_from_stem(stem: str) -> str:
    """'pdf__NCT04256421' -> 'pdf:NCT04256421' (the first '__' separates type from name)."""
    return stem.replace("__", ":", 1)


def iter_documents(text_dir: Path = C.TEXT_DIR) -> Iterator[tuple[str, str]]:
    """Yield (doc_id, text) for every converted document, in a stable order."""
    for path in sorted(text_dir.glob("*.txt")):
        yield doc_id_from_stem(path.stem), path.read_text(encoding="utf-8")


def chunk_document(
    doc_id: str,
    text: str,
    token_offsets: TokenOffsets,
    size: int = DEFAULT_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    locate = make_locator(doc_id, text)  # headings are parsed once per document
    chunks = []
    for idx, (start, end) in enumerate(window_spans(token_offsets(text), size, overlap)):
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#{idx}",
                doc_id=doc_id,
                section=locate(start),
                chunk_idx=idx,
                start=start,
                end=end,
                text=text[start:end],
            )
        )
    return chunks


def chunk_corpus(
    token_offsets: TokenOffsets,
    text_dir: Path = C.TEXT_DIR,
    size: int = DEFAULT_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    out: list[Chunk] = []
    for doc_id, text in iter_documents(text_dir):
        out.extend(chunk_document(doc_id, text, token_offsets, size, overlap))
    return out
