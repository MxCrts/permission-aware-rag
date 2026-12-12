import pytest

from parag.index import Embedder, HybridIndex, check_window, token_counter
from parag.ingest import (IngestionError, _words, chunk_documents, chunk_text, load_documents, parse_document,
                          resolve_supersession)
from parag.models import Document

GOOD = """---
id: d1
department: HR
title: T
author: A
date: 2026-01-01
version: "1.0"
access: [employee]
---
Body text."""


def test_parse_front_matter():
    doc = parse_document(GOOD)
    assert doc.id == "d1" and doc.access == ("employee",) and doc.date == "2026-01-01"


@pytest.mark.parametrize("access_line", ["access: []", "access: employee", ""])
def test_missing_or_invalid_access_is_rejected(access_line):
    """Fail closed: no valid access list -> the document is NOT indexed as public."""
    text = GOOD.replace("access: [employee]", access_line)
    with pytest.raises(IngestionError):
        parse_document(text)


def test_missing_front_matter_rejected():
    with pytest.raises(IngestionError):
        parse_document("# just markdown")


def test_chunk_size_and_overlap():
    paras = [" ".join(f"p{i}w{j}" for j in range(80)) for i in range(10)]  # 800 words
    chunks = chunk_text("\n\n".join(paras), size=300, overlap=50)
    assert len(chunks) >= 3
    assert all(len(c.split()) <= 300 for c in chunks)
    for prev, nxt in zip(chunks, chunks[1:]):
        tail = prev.split()[-20:]
        assert " ".join(tail) in nxt, "consecutive chunks must overlap"
    # Nothing lost: every word appears in some chunk
    words = {w for p in paras for w in p.split()}
    assert words <= {w for c in chunks for w in c.split()}


def test_oversized_paragraph_is_split():
    chunks = chunk_text(" ".join(f"w{i}" for i in range(1000)), size=300, overlap=50)
    assert all(len(c.split()) <= 300 for c in chunks)
    assert "w999" in chunks[-1]


def test_every_chunk_keeps_all_metadata(settings):
    docs = load_documents(settings.corpus_dir)
    chunks = chunk_documents(docs, settings.chunk_size_tokens, settings.chunk_overlap_tokens,
                             length=token_counter(settings.embedding_model))
    by_id = {d.id: d for d in docs}
    assert len(docs) >= 40
    for c in chunks:
        d = by_id[c.doc_id]
        assert (c.title, c.date, c.version, c.access, c.department, c.author) == (
            d.title, d.date, d.version, d.access, d.department, d.author)
    assert any(len([c for c in chunks if c.doc_id == d.id]) > 1 for d in docs), "corpus should exercise multi-chunk docs"


def _doc(i, sup=None):
    return Document(i, "HR", i, "a", "2026-01-01", "1", ("employee",), "x", i, supersedes=sup)


def test_supersession_follows_chains():
    latest = resolve_supersession([_doc("v1"), _doc("v2", "v1"), _doc("v3", "v2")])
    assert latest == {"v1": "v3", "v2": "v3"}


def test_supersession_errors():
    with pytest.raises(IngestionError):
        resolve_supersession([_doc("v2", "missing")])
    with pytest.raises(IngestionError):
        resolve_supersession([_doc("a", "b"), _doc("b", "a")])


# ---------------------------------------------------------------- embedding window (D-035)
def test_token_chunking_bounds_the_indexed_text_title_included():
    title = "A fairly long policy title that also counts"
    body = "\n\n".join(" ".join(f"p{i}w{j}" for j in range(40)) for i in range(12))
    chunks = chunk_text(body, size=60, overlap=10, length=_words, prefix=f"{title}\n")
    assert len(chunks) > 1
    assert all(len(f"{title}\n{c}".split()) <= 60 for c in chunks)


def test_indexed_chunks_fit_the_embedding_window(settings, index):
    """THE property behind D-035: every indexed text (title + chunk) is embedded in full. The window is read
    from the loaded sentence-transformers model (max_seq_length minus [CLS]/[SEP]), not assumed."""
    window = index.embedder.max_content_tokens
    assert settings.chunk_size_tokens <= window
    too_long = {c.chunk_id: index.embedder.count_tokens(c.index_text)
                for c in index.chunks if index.embedder.count_tokens(c.index_text) > window}
    assert not too_long, f"chunks truncated by the embedding model (window {window}): {too_long}"


def test_index_build_refuses_chunks_longer_than_the_window(settings):
    class TinyWindow(Embedder):
        max_content_tokens = 40  # pretend the model only sees 40 tokens

        def encode(self, texts):  # never reached: the build must fail before embedding
            raise AssertionError("embedded despite oversized chunks")

    with pytest.raises(IngestionError, match="exceed the embedding window"):
        HybridIndex.build(settings, embedder=TinyWindow(settings.embedding_model))


def test_check_window_reports_only_oversized_chunks(index):
    count = index.embedder.count_tokens
    sizes = sorted(count(c.index_text) for c in index.chunks)
    limit = sizes[len(sizes) // 2]
    flagged = check_window(index.chunks, count, limit)
    assert flagged and all(count(index.chunks[index.chunk_pos[cid]].index_text) > limit for cid in flagged)
