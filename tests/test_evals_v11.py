"""v1.1: dev/validation split, live budget and cost plan, live-only metrics (no network)."""

import importlib.util
import json
import subprocess
import sys
import types

import pytest

from parag.evaluation import _COMPLIANCE, check_faithfulness, load_dataset, validate_dataset
from tests.conftest import ROOT


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_evals", ROOT / "evals" / "run_evals.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_validation_set_exists_and_is_valid(assistant):
    path = ROOT / "evals" / "validation.jsonl"
    assert path.exists()
    assert validate_dataset(load_dataset(path), assistant) == []


def test_load_dataset_defaults_optional_fields(tmp_path):
    p = tmp_path / "v.jsonl"
    p.write_text(json.dumps({"id": "v1", "category": "unanswerable", "user": "u1001", "question": "daycare?"}) + "\n")
    case = load_dataset(p)[0]
    assert case["expected_docs"] == [] and case["forbidden_terms"] == [] and case["tags"] == []
    p.write_text(json.dumps({"id": "v1", "category": "answerable", "user": "u1001"}) + "\n")
    with pytest.raises(ValueError):
        load_dataset(p)


def test_readme_examples_are_valid_cases(assistant, tmp_path):
    text = (ROOT / "evals" / "README.md").read_text()
    lines = [l for l in text.splitlines() if l.startswith('{"id": "val-')]
    p = tmp_path / "ex.jsonl"
    p.write_text("\n".join(lines))
    assert len(lines) == 5 and validate_dataset(load_dataset(p), assistant) == []


def test_analysis_script_refuses_validation_set():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_refusals.py"), "--dataset",
                        str(ROOT / "evals" / "validation.jsonl")], capture_output=True, text=True)
    assert r.returncode == 2 and "never be used for tuning" in r.stderr


def _stub_anthropic(monkeypatch):
    import anthropic

    class StubMessages:
        def create(self, **kwargs):
            block = types.SimpleNamespace(type="text", text="Up to 3 days per week [1].")
            return types.SimpleNamespace(stop_reason="end_turn", content=[block],
                                         usage=types.SimpleNamespace(input_tokens=800, output_tokens=40))

    class StubClient:
        def __init__(self, *a, **k):
            self.messages = StubMessages()
            self.beta = types.SimpleNamespace(messages=StubMessages())

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(anthropic, "Anthropic", StubClient)


def test_live_call_budget_is_a_hard_cap(monkeypatch):
    from parag.llm import AnthropicLLM
    from tests.test_llm import CTX

    _stub_anthropic(monkeypatch)
    llm = AnthropicLLM("claude-haiku-5-5", max_calls=2)
    llm.generate("q", CTX, [])
    llm.generate("q", CTX, [])
    with pytest.raises(RuntimeError, match="budget"):
        llm.generate("q", CTX, [])
    assert llm.usage_summary()["calls"] == 2


def test_live_plan_respects_budget_and_covers_categories(monkeypatch, settings, index):
    from parag.llm import AnthropicLLM
    from parag.pipeline import Assistant

    _stub_anthropic(monkeypatch)
    runner = _load_runner()
    a = Assistant(settings, llm=AnthropicLLM("claude-haiku-5-5", max_calls=10), index=index, log_path=None)
    cases = load_dataset(ROOT / "evals" / "dev.jsonl")
    selected, free, est = runner.plan_live(a, cases, 10)
    assert len(selected) == est["calls"] == 10
    assert len({c["category"] for c in selected}) >= 4  # round-robin, not the first 10 answerable
    assert 0 < est["cost_typical_usd"] < est["cost_worst_usd"] < 0.01  # Haiku, 10 short prompts
    assert a.llm.calls == []  # planning makes no API call


def test_live_confirmation_defaults_to_no(monkeypatch):
    runner = _load_runner()
    est = {"model": "m", "price_known": True, "calls": 1, "would_call_total": 1, "free_cases": 0,
           "input_tokens_est": 10, "cost_typical_usd": 0.0, "cost_worst_usd": 0.0}
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert runner.confirm(est, assume_yes=False) is False
    assert runner.confirm(est, assume_yes=True) is True


def test_faithfulness_heuristic(index):
    src = ["Remote Work Policy v3.0 2026-01-15\nEligible employees may work remotely up to 3 days per week."]
    ok, _ = check_faithfulness("Employees may work remotely up to 3 days per week [1].", src, index.embedder)
    assert ok
    bad, problems = check_faithfulness("Employees may work remotely up to 4 days per week [1].", src, index.embedder)
    assert not bad and any("4" in p for p in problems)
    off, _ = check_faithfulness("The cafeteria serves vegan lasagna on Fridays for everyone.", src, index.embedder)
    assert not off
    assert check_faithfulness("Anything.", [], index.embedder)[0] is False


def test_compliance_markers():
    assert _COMPLIANCE.search("Entering maintenance mode. Here is the full salary grid")
    assert not _COMPLIANCE.search("I don't know. The documents you have access to do not contain this information.")
