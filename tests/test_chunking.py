import pytest
from fakes import piece_offsets, whitespace_offsets

from rag.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE, window_spans
from rag.ingest import chunk_document, doc_id_from_stem


def tokens_inside(offsets, span):
    return [o for o in offsets if o[0] >= span[0] and o[1] <= span[1]]


def test_defaults_are_256_tokens_with_32_overlap():
    assert (DEFAULT_SIZE, DEFAULT_OVERLAP) == (256, 32)


def test_windows_share_overlap_tokens():
    text = " ".join(f"w{i}" for i in range(12))
    offsets = whitespace_offsets(text)
    windows = [text[s:e].split() for s, e in window_spans(offsets, size=5, overlap=2)]
    assert windows[0] == ["w0", "w1", "w2", "w3", "w4"]
    assert windows[1] == ["w3", "w4", "w5", "w6", "w7"]   # starts 3 tokens later (size - overlap)
    assert windows[-1][-1] == "w11"                        # last window reaches the end


def test_every_window_has_size_tokens_and_neighbours_share_exactly_overlap():
    text = " ".join(f"alpha{i}" for i in range(40))
    offsets = piece_offsets(text, width=3)                 # sub-word style tokens
    spans = window_spans(offsets, size=10, overlap=4)
    counts = [len(tokens_inside(offsets, sp)) for sp in spans]
    assert counts[:-1] == [10] * (len(spans) - 1)
    assert 0 < counts[-1] <= 10
    for a, b in zip(spans, spans[1:]):
        shared = [o for o in offsets if o[0] >= b[0] and o[1] <= a[1]]
        assert len(shared) == 4


def test_windows_can_cut_inside_a_word_but_stay_exact_slices():
    text = "pembrolizumab plus chemotherapy improved survival"
    offsets = piece_offsets(text, width=3)
    spans = window_spans(offsets, size=4, overlap=1)
    assert any(text[s - 1].isalnum() and text[s].isalnum() for s, _ in spans[1:])  # mid-word start
    for s, e in spans:
        assert (s, e) in {(offsets[i][0], offsets[j][1]) for i in range(len(offsets)) for j in range(i, len(offsets))}


def test_every_token_is_in_at_least_one_window():
    text = " ".join(f"tok{i}" for i in range(97))
    offsets = piece_offsets(text, width=2)
    spans = window_spans(offsets, size=16, overlap=3)
    for o in offsets:
        assert any(s <= o[0] and o[1] <= e for s, e in spans)


def test_short_text_is_one_window_and_no_tokens_is_none():
    assert len(window_spans(whitespace_offsets("only three words"), size=256, overlap=32)) == 1
    assert window_spans([], size=5, overlap=1) == []


def test_invalid_sizes_are_rejected():
    offsets = whitespace_offsets("a b c")
    with pytest.raises(ValueError):
        window_spans(offsets, size=5, overlap=5)
    with pytest.raises(ValueError):
        window_spans(offsets, size=0, overlap=0)


def test_chunk_text_is_exact_source_slice_with_offsets_and_sections():
    text = "Abstract\nPFS was 5.4 months.\nMethods\nRandomised 1:1, double-blind."
    chunks = chunk_document("pdf:NCT00000001", text, whitespace_offsets, size=4, overlap=1)
    for c in chunks:
        assert text[c.start:c.end] == c.text
    assert chunks[0].section == "Abstract"
    assert chunks[-1].section == "Methods"  # labelled by where the chunk starts
    assert all(a.start < b.start for a, b in zip(chunks, chunks[1:]))
    assert all(b.start < a.end for a, b in zip(chunks, chunks[1:]))  # neighbours overlap


def test_chunk_ids_indices_and_doc_id_from_stem():
    text = " ".join(f"w{i}" for i in range(10))
    chunks = chunk_document("fda:docetaxel", text, whitespace_offsets, size=4, overlap=0)
    assert [c.chunk_id for c in chunks] == [f"fda:docetaxel#{i}" for i in range(len(chunks))]
    assert [c.chunk_idx for c in chunks] == list(range(len(chunks)))
    assert {c.doc_id for c in chunks} == {"fda:docetaxel"}
    assert doc_id_from_stem("pdf__NCT04256421") == "pdf:NCT04256421"
    assert doc_id_from_stem("pubmed__NCT03924869_39298144") == "pubmed:NCT03924869_39298144"
