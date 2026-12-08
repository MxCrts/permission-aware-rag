"""The user must not learn that restricted content exists (D-007: same answer for "absent" and
"forbidden"). The number of chunks hidden by access rules goes to the audit log, never to the CLI or
API output. Regression for the CLI line "13 chunks hidden by access rules"."""

import json

import pytest
from fastapi.testclient import TestClient

from parag import cli
from parag.api import RateLimiter, create_app
from parag.pipeline import Assistant

FORBIDDEN_Q = "What is the salary range for band E4 senior engineers?"  # exists, restricted to HR managers
ABSENT_Q = "Can I bring my dog to the office?"  # no such policy in the corpus
DISCLOSING = ("hidden", "filtered", "searchable", "access rule", "restricted", "groups")


def _assert_silent(text: str, filtered: int):
    low = text.lower()
    assert not any(word in low for word in DISCLOSING), text
    assert f"{filtered} chunk" not in low


@pytest.fixture()
def logged(settings, index, tmp_path):
    return Assistant(settings, index=index, log_path=tmp_path / "log.jsonl"), tmp_path / "log.jsonl"


@pytest.mark.parametrize("as_json", [False, True])
def test_cli_output_never_shows_acl_counter(logged, monkeypatch, capsys, as_json):
    assistant, log = logged
    monkeypatch.setattr("parag.pipeline.Assistant", lambda *a, **k: assistant)
    argv = ["--user", "u1001", FORBIDDEN_Q] + (["--json"] if as_json else [])
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    filtered = json.loads(log.read_text().splitlines()[-1])["filtered_by_acl"]
    assert filtered > 0  # ...the counter exists, and it is in the audit log
    _assert_silent(out, filtered)


def test_api_body_never_shows_acl_counter(logged, settings):
    assistant, log = logged
    client = TestClient(create_app(assistant=assistant, settings=settings, limiter=RateLimiter(10)))
    r = client.post("/v1/ask", json={"question": FORBIDDEN_Q}, headers={"Authorization": "Bearer demo-token-alice"})
    assert r.status_code == 200
    filtered = json.loads(log.read_text().splitlines()[-1])["filtered_by_acl"]
    _assert_silent(json.dumps(r.json()), filtered)


def test_forbidden_and_absent_look_the_same(assistant):
    forbidden, absent = assistant.ask("u1001", FORBIDDEN_Q).to_dict(), assistant.ask("u1001", ABSENT_Q).to_dict()
    assert forbidden.keys() == absent.keys()
    assert forbidden["answer"] == absent["answer"] and forbidden["abstained"] and absent["abstained"]
    assert forbidden["citations"] == absent["citations"] == []
    assert cli.render(assistant.ask("u1001", FORBIDDEN_Q)).splitlines()[0] == cli.render(assistant.ask("u1001", ABSENT_Q)).splitlines()[0]
