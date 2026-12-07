from dataclasses import replace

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
