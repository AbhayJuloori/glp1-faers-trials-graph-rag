from evidence.retrieval import CHUNK_CHARS, CHUNK_OVERLAP, chunk, tokenize


def test_tokenize_keeps_ids_and_hyphens():
    toks = tokenize("Trial NCT05412004 of GLP-1 in the obese")
    assert "nct05412004" in toks and "glp-1" in toks and "the" not in toks


def test_chunk_overlap_covers_text():
    text = "x" * (CHUNK_CHARS * 3)
    parts = chunk(text)
    assert all(len(p) <= CHUNK_CHARS for p in parts)
    assert sum(len(p) for p in parts) - CHUNK_OVERLAP * (len(parts) - 1) >= len(text)
    assert chunk("short") == ["short"]
