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

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(result.answer.text)
    if result.answer.citations:
        print("\nSources:")
        for c in result.answer.citations:
            print("  " + c.render())
    t = result.timings_ms
    print(
        f"\n[{result.answer.backend} | retrieval {t['retrieval_total_ms']:.0f} ms | "
        f"generation {t['generation_ms']:.0f} ms | {result.retrieval.filtered_by_acl} chunks hidden by access rules]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
