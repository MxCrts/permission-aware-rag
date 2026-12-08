"""Command line: ask --user <id> "question" [--live] [--json] [--mode hybrid|bm25|dense]"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .config import Settings
from .index import MODES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ask", description="Ask Corvane's permission-aware assistant.")
    parser.add_argument("question", nargs="?", help="the question to ask")
    parser.add_argument("--user", "-u", help="user id from data/directory.json (e.g. u1001)")
    parser.add_argument("--live", action="store_true", help="use the real Anthropic model (needs ANTHROPIC_API_KEY)")
    parser.add_argument("--mode", choices=MODES, default="hybrid", help="retrieval mode (default: hybrid)")
    parser.add_argument("--json", action="store_true", help="print the full JSON result")
    parser.add_argument("--list-users", action="store_true", help="list demo users and their groups")
    args = parser.parse_args(argv)

    settings = Settings()
    if args.list_users:
        data = json.loads(settings.directory_path.read_text(encoding="utf-8"))
        for uid, u in data["users"].items():
            status = "" if u.get("active") else "  (inactive)"
            print(f"{uid}  {u['name']:<16} {u['title']:<28} {', '.join(u['groups'])}{status}")
        return 0
    if not args.user or not args.question:
        parser.error("--user and a question are required")

    if args.live and not os.environ.get("ANTHROPIC_API_KEY"):
        print("error: --live requires ANTHROPIC_API_KEY to be set", file=sys.stderr)
        return 2

    from .llm import make_llm
    from .pipeline import Assistant, InactiveUserError, UnknownUserError

    assistant = Assistant(settings, llm=make_llm(args.live, settings.anthropic_model) if args.live else None)
    try:
        result = assistant.ask(args.user, args.question, mode=args.mode)
    except UnknownUserError:
        print(f"error: unknown user {args.user!r}", file=sys.stderr)
        return 3
    except InactiveUserError:
        print(f"error: user {args.user!r} is inactive", file=sys.stderr)
        return 4

    print(render(result, as_json=args.json))
    return 0


def render(result, as_json: bool = False) -> str:
    """User-facing output. Built only from `AskResult.to_dict()` - the same allow-list as the API - so it
    can never show how much content the access rules hid (that count goes to the audit log only, D-028; see D-007)."""
    data = result.to_dict()
    if as_json:
        return json.dumps(data, indent=2, ensure_ascii=False)
    lines = [data["answer"]]
    if result.answer.citations:
        lines += ["", "Sources:", *("  " + c.render() for c in result.answer.citations)]
    t = data["timings_ms"]
    lines += ["", f"[{data['backend']} | retrieval {t['retrieval_total_ms']:.0f} ms | generation {t['generation_ms']:.0f} ms]"]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
