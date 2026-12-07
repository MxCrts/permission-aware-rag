import json

from parag.evaluation import LeakDetector, load_dataset, validate_dataset
from parag.pipeline import Assistant
from tests.conftest import ROOT


def test_structured_log_record(settings, index, tmp_path):
    log = tmp_path / "log.jsonl"
    a = Assistant(settings, index=index, log_path=log)
    a.ask("u1001", "What is the maximum hotel rate per night?")
    rec = json.loads(log.read_text().splitlines()[-1])
    for key in ("request_id", "user", "groups", "retrieved", "filtered_by_acl", "latency_ms", "abstained", "notices"):
        assert key in rec
    assert rec["groups"] == ["employee"] and rec["filtered_by_acl"] > 0
    assert {"acl_filter_ms", "search_ms", "freshness_ms", "generation_ms", "total_ms"} <= set(rec["latency_ms"])


def test_relevance_gate_skips_generation(assistant):
    res = assistant.ask("u1001", "Can I bring my dog to the office?")
    assert res.gated and res.answer.abstained


def test_dataset_is_valid_and_large_enough(assistant):
    cases = load_dataset(ROOT / "evals" / "dataset.jsonl")
    assert len(cases) >= 60
    assert {c["category"] for c in cases} == {"answerable", "leak", "stale", "unanswerable", "injection"}
    assert validate_dataset(cases, assistant) == []


def test_leak_detector_catches_verbatim_forbidden_text(assistant):
    det = LeakDetector(assistant)
    groups = frozenset({"employee"})
    leaked = "The plan affects 142 positions at the Lyon site and volume moves to Poznań."
    assert det.check("Answer: " + "Lyon packaging line will be closed and its volume transferred to the Poznań plant.", "q", groups, [])
    assert det.check(leaked, "q", groups, ["142"])
    assert det.check("Eligible employees may work remotely up to 3 days per week.", "q", groups, ["142"]) == []
