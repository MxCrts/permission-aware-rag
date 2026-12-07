import pytest

from parag.ingest import IngestionError, chunk_documents, chunk_text, load_documents, parse_document, resolve_supersession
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
    chunks = chunk_documents(docs, settings.chunk_size_words, settings.chunk_overlap_words)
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
