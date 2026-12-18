"""Fixed-size chunking by embedder tokens, with overlap.

A chunk is a window of `size` tokens. The next window starts `size - overlap` tokens later, so
neighbouring chunks share `overlap` tokens and a fact that straddles a boundary is not cut in half
in every chunk.

Windows are counted in tokens of the embedder's own tokenizer (special tokens excluded: [CLS]
and [SEP] add 2 more when the model reads a chunk). The tokenizer is passed in as a function that
returns the character offsets of every token. A chunk is then the exact slice of the original text
from the first token's start to the last token's end. Token ids are never decoded back into text,
so punctuation, line breaks and spelling stay exactly as in the source and can be matched against
gold quotes.
"""

from __future__ import annotations

from collections.abc import Callable

DEFAULT_SIZE = 256     # content tokens per chunk (258 with [CLS] and [SEP], well under 512)
DEFAULT_OVERLAP = 32   # content tokens shared with the next chunk

# text -> (start, end) character offsets of each content token, in order
TokenOffsets = Callable[[str], list[tuple[int, int]]]


def window_spans(
    offsets: list[tuple[int, int]], size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP
) -> list[tuple[int, int]]:
    """Character spans of the fixed-size token windows. No tokens gives no windows."""
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    step = size - overlap
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(offsets):
        j = min(i + size, len(offsets))
        spans.append((offsets[i][0], offsets[j - 1][1]))
        if j == len(offsets):
            break  # the last window already reaches the end of the text
        i += step
    return spans
