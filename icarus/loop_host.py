"""Persistent loop host binding Simulacra / Golem to an SLM."""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .config import IcarusConfig
from .decision import build_messages, extract_event_id, parse_decision
from .slm_client import OpenAICompatibleSLMClient


def load_golem_loop(simulacra_path: Path):
    """Imports Simulacra's scripts/golem_loop.py from the external Simulacra checkout."""
    scripts_dir = simulacra_path / "scripts"
    if not scripts_dir.is_dir():
        raise FileNotFoundError(
            f"Simulacra scripts directory not found at {scripts_dir}. "
            "Set SIMULACRA_PATH or pass --simulacra-path."
        )
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import golem_loop  # type: ignore

    return golem_loop


def make_decide_callback(
    client: OpenAICompatibleSLMClient,
    config: IcarusConfig,
    *,
    character_id: Optional[str] = None,
    on_think: Optional[Callable[[str], None]] = None,
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Creates a golem_loop.wake_character() `decide(request)` callback backed by an SLM."""
    grammar_text: Optional[str] = None
    if config.use_grammar and config.grammar_path and config.grammar_path.is_file():
        grammar_text = config.grammar_path.read_text(encoding="utf-8")

    def decide(payload: Dict[str, Any]) -> Dict[str, Any]:
        event_id = extract_event_id(payload)
        messages = build_messages(payload, compact=config.compact_request)
        last_issues = []

        for attempt in range(config.max_retries + 1):
            raw = client.chat_completion(
                messages,
                temperature=config.temperature if attempt == 0 else max(0.2, config.temperature - 0.3),
                max_tokens=config.max_tokens,
                grammar=grammar_text,
            )
            decision, think, issues = parse_decision(
                raw,
                expected_event_id=event_id,
                character_id=character_id,
            )
            if decision is not None:
                if think and on_think:
                    on_think(think)
                return decision

            last_issues = issues
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous JSON failed validation: {'; '.join(issues)}. "
                        f"Respond with ONLY one valid JSON object whose \"id\" is \"{event_id}\"."
                    ),
                }
            )

        raise RuntimeError(
            f"SLM failed to produce a valid Golem decision after {config.max_retries + 1} attempts: "
            f"{'; '.join(last_issues)}"
        )

    return decide


def _build_client(config: IcarusConfig) -> OpenAICompatibleSLMClient:
    return OpenAICompatibleSLMClient(
        base_url=config.slm_base_url,
        model=config.slm_model,
        api_key=config.slm_api_key,
        timeout_seconds=config.timeout_seconds,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Icarus — Simulacra / Golem SLM persistent host")
    parser.add_argument("--simulacra-path", type=Path, default=None, help="Path to Simulacra checkout")
    parser.add_argument("--slm-url", default=None, help="OpenAI-compatible SLM endpoint (default: http://127.0.0.1:8080/v1)")
    parser.add_argument("--model", default=None, help="Model name for the SLM endpoint")
    parser.add_argument("--full-request", action="store_true", help="Disable mobile/SLM request compaction")
    parser.add_argument("--split-cache", action="store_true", help="Use Golem prompt_cache_split() for KV cache reuse")
    parser.add_argument("--use-grammar", action="store_true", help="Send GBNF grammar to llama-server")
    parser.add_argument("--show-think", action="store_true", help="Print private [THINK] blocks to stderr")

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize a character SQLite runtime database")
    p_init.add_argument("--db", type=Path, required=True)
    p_init.add_argument("--card", type=Path, required=True)
    p_init.add_argument("--log", type=Path, default=None)
    p_init.add_argument("--idle-seconds", type=int, default=3600)

    p_wake = sub.add_parser("wake", help="Run a single quiet wake or incoming message turn")
    p_wake.add_argument("--db", type=Path, required=True)
    p_wake.add_argument("--character-id", default=None)
    p_wake.add_argument("--message", default=None, help="Incoming message text (omit for quiet wake)")
    p_wake.add_argument("--event-id", default=None)

    p_chat = sub.add_parser("chat", help="Interactive terminal chat bound to a persistent Golem DB")
    p_chat.add_argument("--db", type=Path, required=True)
    p_chat.add_argument("--character-id", default=None)

    p_daemon = sub.add_parser("daemon", help="Run a scheduled autonomous heartbeat loop")
    p_daemon.add_argument("--db", type=Path, required=True)
    p_daemon.add_argument("--character-id", default=None)
    p_daemon.add_argument("--interval-seconds", type=int, default=300)

    args = parser.parse_args(argv)
    config = IcarusConfig()
    if args.simulacra_path:
        config.simulacra_path = args.simulacra_path.expanduser().resolve()
    if args.slm_url:
        config.slm_base_url = args.slm_url
    if args.model:
        config.slm_model = args.model
    if args.full_request:
        config.compact_request = False
    if args.split_cache:
        config.split_cache = True
    if args.use_grammar:
        config.use_grammar = True

    gl = load_golem_loop(config.simulacra_path)

    if args.cmd == "init":
        result = gl.initialize_character(
            args.db, args.card, log=args.log, idle_seconds=args.idle_seconds
        )
        print(json.dumps(result, indent=2))
        return 0

    client = _build_client(config)
    on_think = (lambda t: print(f"[THINK] {t}", file=sys.stderr)) if args.show_think else None
    decide = make_decide_callback(
        client, config, character_id=getattr(args, "character_id", None), on_think=on_think
    )

    if args.cmd == "wake":
        event = None
        if args.message is not None:
            event = {
                "id": args.event_id or f"msg_{uuid.uuid4().hex[:10]}",
                "kind": "incoming",
                "context": args.message,
            }
        result = gl.wake_character(
            args.db,
            decide,
            event=event,
            compact=True,
            split_cache=config.split_cache,
            character_id=args.character_id,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "chat":
        print("Icarus interactive chat (Ctrl-D or /quit to exit)")
        while True:
            try:
                line = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line or line in {"/quit", "/exit"}:
                if line in {"/quit", "/exit"}:
                    break
                continue
            event = {
                "id": f"chat_{uuid.uuid4().hex[:10]}",
                "kind": "incoming",
                "context": line,
            }
            result = gl.wake_character(
                args.db,
                decide,
                event=event,
                compact=True,
                split_cache=config.split_cache,
                character_id=args.character_id,
            )
            for ev in result.get("events", []):
                reply = ev.get("reply")
                if reply:
                    print(f"\n{reply}\n")
        return 0

    if args.cmd == "daemon":
        print(f"Icarus heartbeat daemon running every {args.interval_seconds}s on {args.db}")
        while True:
            try:
                result = gl.wake_character(
                    args.db,
                    decide,
                    compact=True,
                    split_cache=config.split_cache,
                    character_id=args.character_id,
                )
                print(json.dumps(result, ensure_ascii=False), flush=True)
            except KeyboardInterrupt:
                break
            except Exception as exc:
                print(f"[WARN] Wake failed: {exc}", file=sys.stderr, flush=True)
            time.sleep(args.interval_seconds)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
