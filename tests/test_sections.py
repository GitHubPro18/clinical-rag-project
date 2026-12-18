from rag.sections import detect_section, make_locator

PDF = (
    "Front page text\n"
    "Abstract\n"
    "Background on the trial.\n"
    "Methods\n"
    "We randomised patients.\n"
    "Results\n"
    "PFS improved.\n"
    "Discussion\n"
    "Limitations.\n"
)


def test_pdf_front_matter_before_abstract():
    assert detect_section("pdf:NCT00000001", PDF, 0) == "Front matter"


def test_pdf_abstract_span_ends_at_methods():
    pos = PDF.index("Background")
    assert detect_section("pdf:NCT00000001", PDF, pos) == "Abstract"


def test_pdf_later_headings_are_coarse_labels():
    assert detect_section("pdf:NCT00000001", PDF, PDF.index("randomised")) == "Methods"
    assert detect_section("pdf:NCT00000001", PDF, PDF.index("PFS improved")) == "Results"
    assert detect_section("pdf:NCT00000001", PDF, PDF.index("Limitations")) == "Discussion"


FDA = (
    "=== SECTION: effective_time ===\n20200101\n"
    "=== SECTION: boxed_warning ===\nRisk of serious harm.\n"
)


def test_fda_label_uses_openfda_key():
    assert detect_section("fda:docetaxel", FDA, FDA.index("20200101")) == "effective_time"
    assert detect_section("fda:docetaxel", FDA, FDA.index("Risk")) == "boxed_warning"


def test_fda_text_before_first_marker_is_unknown():
    assert detect_section("fda:docetaxel", "no marker here", 3) == "?"


def test_pubmed_is_always_unknown():
    assert detect_section("pubmed:NCT00000001_1", PDF, 10) == "?"


def test_locator_matches_single_call_helper():
    loc = make_locator("pdf:NCT00000001", PDF)
    for pos in range(0, len(PDF), 7):
        assert loc(pos) == detect_section("pdf:NCT00000001", PDF, pos)
