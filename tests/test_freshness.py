from dataclasses import replace

import pytest

from parag.acl import allowed_indices
from parag.config import Settings
from parag.index import HybridIndex
from parag.models import User
from parag.retriever import Retriever
from tests.conftest import HashEmbedder, write_doc

EMPLOYEE = User("u", "U", frozenset({"employee"}), True)


def test_superseded_versions_are_marked(index):
    old = [c for c in index.chunks if c.doc_id == "hr-remote-work-2023"]
    assert old and all(c.superseded_by == "hr-remote-work-2026" for c in old)
    assert all(c.superseded_by is None for c in index.chunks if c.doc_id == "hr-remote-work-2026")


def test_latest_version_used_and_conflict_flagged(assistant):
    res = assistant.ask("u1001", "How many days per week can I work remotely?")
    docs = [rc.chunk.doc_id for rc in res.retrieval.chunks]
    assert "hr-remote-work-2026" in docs and "hr-remote-work-2023" not in docs
    assert any(n.old_doc_id == "hr-remote-work-2023" and n.new_doc_id == "hr-remote-work-2026" for n in res.retrieval.notices)
    assert "3 days" in res.answer.text and "2 days" not in res.answer.text
    assert "2026-01-15" in res.answer.text  # the source date is shown
    assert "Version conflict" in res.answer.text


def _mini_index(tmp_path, new_access):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    base = {"department": "HR", "author": "a", "title": "Bicycle Policy"}
    write_doc(corpus, "old.md", {**base, "id": "bike-2023", "date": "2023-01-01", "version": "1", "access": ["employee"]},
              "The bicycle allowance is 10 euros per month for cycling to work.")
    write_doc(corpus, "new.md", {**base, "id": "bike-2026", "date": "2026-01-01", "version": "2", "access": new_access,
                                 "supersedes": "bike-2023"},
              "The bicycle allowance is 40 euros per month for cycling to work.")
    write_doc(corpus, "other.md", {**base, "id": "canteen", "title": "Canteen", "date": "2025-01-01", "version": "1",
                                   "access": ["employee"]}, "The canteen opens at noon.")
    settings = replace(Settings(), corpus_dir=corpus, index_dir=tmp_path / "idx")
    return HybridIndex.build(settings, embedder=HashEmbedder())


def test_new_version_injected_even_if_not_ranked(tmp_path):
    idx = _mini_index(tmp_path, ["employee"])
    res = Retriever(idx).retrieve(EMPLOYEE, "bicycle allowance per month", top_k=2)
    docs = [rc.chunk.doc_id for rc in res.chunks]
    assert docs[0] == "bike-2026" and "bike-2023" not in docs
    assert res.dropped_superseded == ["bike-2023#0"]


def test_old_version_kept_with_warning_when_new_one_is_not_readable(tmp_path):
    """Never reveal a newer document the user cannot read; warn instead."""
    idx = _mini_index(tmp_path, ["hr_manager"])
    res = Retriever(idx).retrieve(EMPLOYEE, "bicycle allowance per month", top_k=2)
    docs = [rc.chunk.doc_id for rc in res.chunks]
    assert "bike-2026" not in docs and "bike-2023" in docs
    assert res.notices and res.notices[0].new_doc_id is None
    assert "Bicycle Policy (v2" not in res.notices[0].message()


def _rewritten_index(tmp_path):
    """The current version is worded differently from the old one, so the two have different scores."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    base = {"department": "HR", "author": "a", "title": "Bicycle Policy"}
    write_doc(corpus, "old.md", {**base, "id": "bike-2023", "date": "2023-01-01", "version": "1", "access": ["employee"]},
              "The bicycle allowance is 10 euros per month for cycling to work.")
    write_doc(corpus, "new.md", {**base, "id": "bike-2026", "date": "2026-01-01", "version": "2", "access": ["employee"],
                                 "supersedes": "bike-2023"},
              "Cyclists receive a subsidy of 40 euros. Secure parking is in building B.")
    write_doc(corpus, "other.md", {**base, "id": "canteen", "title": "Canteen", "date": "2025-01-01", "version": "1",
                                   "access": ["employee"]}, "The canteen opens at noon.")
    settings = replace(Settings(), corpus_dir=corpus, index_dir=tmp_path / "idx")
    return HybridIndex.build(settings, embedder=HashEmbedder())


@pytest.mark.parametrize("mode", ["hybrid", "dense", "bm25"])
def test_inserted_current_version_keeps_its_own_score_and_similarity(tmp_path, mode):
    """D-035: the chunk inserted in place of an outdated one must not inherit the old chunk's cosine or
    score. Otherwise the relevance gate and the logs judge a text that is not the one sent to the model."""
    idx = _rewritten_index(tmp_path)
    query = "bicycle allowance per month"
    allowed = allowed_indices(idx.chunks, EMPLOYEE)
    candidates = {r.chunk.chunk_id: r for r in idx.search(query, allowed, mode=mode)}
    old = candidates["bike-2023#0"]

    res = Retriever(idx).retrieve(EMPLOYEE, query, mode=mode, top_k=2)
    new = next(rc for rc in res.chunks if rc.chunk.doc_id == "bike-2026")
    own_sim = idx.similarity(query, idx.chunk_pos["bike-2026#0"]) if mode != "bm25" else 0.0
    assert new.dense_similarity == pytest.approx(own_sim)
    own = candidates.get("bike-2026#0")
    assert new.score == pytest.approx(own.score if own else 0.0)
    if mode != "bm25":
        assert new.dense_similarity != pytest.approx(old.dense_similarity)
    assert new.score != pytest.approx(old.score)
