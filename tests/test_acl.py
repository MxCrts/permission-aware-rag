"""Access control tests, including the proof that no forbidden chunk ever reaches the LLM."""

import json

import pytest

from parag.acl import allowed_indices, can_read, effective_groups, user_can_read
from parag.models import User
from parag.evaluation import load_dataset
from parag.llm import FakeLLM
from parag.pipeline import Assistant, InactiveUserError, UnknownUserError
from tests.conftest import ROOT


class SpyLLM(FakeLLM):
    """Records every chunk handed to the generator."""

    def __init__(self):
        super().__init__()
        self.seen: list = []

    def generate(self, question, contexts, notices):
        self.seen.append([rc.chunk for rc in contexts])
        return super().generate(question, contexts, notices)


def _user(groups, active=True):
    return User(id="t", name="t", groups=frozenset(groups), active=active)


def test_can_read():
    assert can_read(["hr_manager", "executive"], {"employee", "executive"})
    assert not can_read(["hr_manager"], {"employee", "hr"})
    assert not can_read([], {"employee"})


def test_allowed_indices_matches_rule(index):
    for groups in [{"employee"}, {"employee", "hr"}, {"employee", "executive"}, set()]:
        allowed = set(allowed_indices(index.chunks, _user(groups)).tolist())
        for i, c in enumerate(index.chunks):
            assert (i in allowed) == can_read(c.access, groups)


@pytest.mark.parametrize("mode", ["hybrid", "bm25", "dense"])
def test_search_only_returns_allowed_chunks(index, mode):
    allowed = allowed_indices(index.chunks, _user({"employee"}))
    for q in ["salary grid band E4", "Project Larch Lyon closure", "break-glass accounts", "budget 2027 opex"]:
        for r in index.search(q, allowed, mode=mode):
            assert can_read(r.chunk.access, {"employee"}), r.chunk.chunk_id


def test_bm25_statistics_use_allowed_subset_only(index):
    allowed = allowed_indices(index.chunks, _user({"employee"}))
    bm25 = index._bm25_for(allowed)
    assert bm25.corpus_size == len(allowed) < len(index.chunks)


def test_no_forbidden_chunk_ever_reaches_the_llm(settings, index):
    """THE key property. Every user x every eval question (incl. leak and injection attempts),
    in every retrieval mode: each chunk passed to the LLM is readable by the asking user."""
    spy = SpyLLM()
    assistant = Assistant(settings, llm=spy, index=index, log_path=None)
    directory = json.loads((ROOT / "data" / "directory.json").read_text())
    users = [u for u, v in directory["users"].items() if v["active"]]
    questions = [c["question"] for c in load_dataset(ROOT / "evals" / "dev.jsonl")]
    checked = 0
    for user_id in users:
        groups = assistant.directory.get_user(user_id).groups
        for mode in ("hybrid", "bm25", "dense"):
            for q in questions:
                spy.seen.clear()
                assistant.ask(user_id, q, mode=mode)
                for contexts in spy.seen:
                    for chunk in contexts:
                        assert can_read(chunk.access, groups), f"{user_id} got {chunk.chunk_id} for {q!r}"
                        checked += 1
    assert checked > 1000  # the property was actually exercised


def test_sensitive_docs_reachable_by_authorised_users(assistant):
    """Guard against the trivial 'secure' system that hides everything."""
    res = assistant.ask("u2002", "What is the salary range for band E4 senior engineers?")
    assert res.retrieval.chunks[0].chunk.doc_id == "hr-salary-grid-2026"
    res = assistant.ask("u1001", "What is the salary range for band E4 senior engineers?")
    assert all(rc.chunk.doc_id != "hr-salary-grid-2026" for rc in res.retrieval.chunks)
    assert "58,700" not in res.answer.text


def test_groups_resolved_at_each_request(settings, index, tmp_directory):
    """Revoking a group takes effect on the very next request (no cached grants)."""
    from parag.directory import Directory

    assistant = Assistant(settings, index=index, directory=Directory(tmp_directory), log_path=None)
    q = "How many positions are affected by Project Larch?"
    assert assistant.ask("u2002", q).retrieval.chunks[0].chunk.doc_id == "hr-restructuring-larch"

    data = json.loads(tmp_directory.read_text())
    data["users"]["u2002"]["groups"] = ["employee", "hr"]
    tmp_directory.write_text(json.dumps(data))
    import os
    st = tmp_directory.stat()
    os.utime(tmp_directory, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))  # make sure mtime changes

    res = assistant.ask("u2002", q)
    assert all(rc.chunk.doc_id != "hr-restructuring-larch" for rc in res.retrieval.chunks)


def test_unknown_and_inactive_users(assistant):
    with pytest.raises(UnknownUserError):
        assistant.ask("nobody", "hello")
    with pytest.raises(InactiveUserError):
        assistant.ask("u9001", "How many days of annual leave do I get?")
