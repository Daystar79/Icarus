"""Persistent loop host binding Simulacra to an SLM."""

from __future__ import annotations

import argparse
import json
import logging
import re
import signal
import sys
import textwrap
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import yaml

from .config import IcarusConfig
from .decision import (
    build_messages,
    extract_event_id,
    extract_event_kind,
    extract_identity_anchor,
    extract_recent_replies,
    parse_decision,
)
from .slm_client import OpenAICompatibleSLMClient

LOGGER = logging.getLogger("icarus.loop_host")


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


def validate_init_files(card: Path, log: Optional[Path] = None) -> Dict[str, Optional[str]]:
    """Pre-flight validation for character card and optional legacy YAML log before DB init."""
    def _load_yaml_dict(path: Path, label: str) -> Dict[str, Any]:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"Malformed YAML in {label} ({path}): {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Malformed YAML in {label} ({path}): expected a mapping")
        return data

    card_data = _load_yaml_dict(card, "card")
    card_cid = card_data.get("character_id")
    card_cid_str = str(card_cid).strip() if isinstance(card_cid, str) and card_cid.strip() else None

    log_cid_str: Optional[str] = None
    if log is not None:
        log_data = _load_yaml_dict(log, "log")
        log_cid = log_data.get("character_id")
        log_cid_str = str(log_cid).strip() if isinstance(log_cid, str) and log_cid.strip() else None
        if card_cid_str and log_cid_str and card_cid_str != log_cid_str:
            raise ValueError(
                f"character_id mismatch between card ({card_cid_str!r}) and log ({log_cid_str!r})"
            )

    return {"card_character_id": card_cid_str, "log_character_id": log_cid_str}


def format_chat_reply(reply: str, *, action: Optional[str] = None, width: int = 80) -> str:
    """Formats a character reply for terminal chat, splitting *stage* beats and wrapping lines."""
    text = reply.strip()
    has_somatic = bool(re.search(r"\*[^*\n]+\*", text))
    segments: list[str] = []
    if not has_somatic and action and action.strip():
        segments.append(f"*{action.strip()}*")

    parts = re.split(r"(\*[^*\n]+\*)", text)
    for part in parts:
        cleaned = " ".join(part.split()).strip()
        if cleaned:
            segments.append(cleaned)

    wrapped = [
        textwrap.fill(seg, width=max(10, width), break_long_words=False, break_on_hyphens=False)
        for seg in segments
    ]
    return "\n\n".join(wrapped)


def make_decide_callback(
    client: OpenAICompatibleSLMClient,
    config: IcarusConfig,
    *,
    character_id: Optional[str] = None,
    on_think: Optional[Callable[[str], None]] = None,
    on_delta: Optional[Callable[[str], None]] = None,
    on_raw: Optional[Callable[..., None]] = None,
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Creates a Simulacra wake_character() `decide(request)` callback backed by an SLM."""
    grammar_text: Optional[str] = None
    if config.use_grammar and config.grammar_path and config.grammar_path.is_file():
        grammar_text = config.grammar_path.read_text(encoding="utf-8")

    def decide(payload: Dict[str, Any]) -> Dict[str, Any]:
        event_id = extract_event_id(payload)
        require_reply = extract_event_kind(payload) == "incoming"
        identity_anchor = extract_identity_anchor(payload)
        recent_replies = extract_recent_replies(payload) if config.check_repetition else None
        messages = build_messages(payload, compact=config.compact_request)
        last_issues = []

        for attempt in range(config.max_retries + 1):
            repetition_retry = attempt > 0 and all(
                ("repeats phrase" in issue or "repeats opener" in issue) for issue in last_issues
            )
            if attempt == 0:
                temp = config.temperature
            elif repetition_retry:
                temp = min(1.0, config.temperature + 0.15 * attempt)
            else:
                temp = max(0.2, config.temperature - 0.3)

            call_kwargs: Dict[str, Any] = {
                "temperature": temp,
                "max_tokens": config.max_tokens,
                "grammar": grammar_text,
                "stream": config.streaming,
            }
            if on_delta is not None and config.streaming:
                call_kwargs["on_delta"] = on_delta
            freq_pen = config.frequency_penalty + (0.25 * attempt if repetition_retry else 0.0)
            pres_pen = config.presence_penalty + (0.25 * attempt if repetition_retry else 0.0)
            if freq_pen:
                call_kwargs["frequency_penalty"] = min(2.0, freq_pen)
            if pres_pen:
                call_kwargs["presence_penalty"] = min(2.0, pres_pen)
            # Disable DRY on hard schema/ID retries so it never mutates verbatim event.id strings.
            use_dry = config.dry_multiplier > 0.0 and (attempt == 0 or repetition_retry)
            if use_dry:
                call_kwargs["dry_multiplier"] = config.dry_multiplier
                call_kwargs["dry_allowed_length"] = config.dry_allowed_length
            if config.split_cache:
                call_kwargs["cache_prompt"] = True

            raw = client.chat_completion(messages, **call_kwargs)
            if on_raw is not None:
                on_raw(attempt + 1, raw, payload)
            decision, think, issues = parse_decision(
                raw,
                expected_event_id=event_id,
                character_id=character_id,
                identity_anchor=identity_anchor,
                recent_replies=recent_replies,
                request_payload=payload,
                require_reply=require_reply,
                require_body_check=True,
            )
            if decision is not None:
                if think and on_think:
                    on_think(think)
                return decision

            # If only a soft cross-turn repetition warning remains on the final attempt,
            # accept the otherwise schema-valid decision rather than failing the turn.
            if attempt == config.max_retries and issues and all(
                ("repeats phrase" in issue or "repeats opener" in issue) for issue in issues
            ):
                fallback_decision, fallback_think, fallback_issues = parse_decision(
                    raw,
                    expected_event_id=event_id,
                    character_id=character_id,
                    identity_anchor=identity_anchor,
                    recent_replies=None,
                    request_payload=payload,
                    require_reply=require_reply,
                    require_body_check=True,
                )
                if fallback_decision is not None and not fallback_issues:
                    LOGGER.warning("Accepting reply after repetition retries: %s", "; ".join(issues))
                    if fallback_think and on_think:
                        on_think(fallback_think)
                    return fallback_decision

            last_issues = issues
            _think, body_only, _ = split_think_and_body(raw)
            retry_assistant = body_only if body_only.strip() else raw
            messages.append({"role": "assistant", "content": retry_assistant})
            stage_hint = (
                " Keep presentation.says as plain spoken words with NO asterisks (*) or stage directions; "
                "put actions in presentation.does, visible feelings in presentation.emotion, and bodily tells in presentation.tell."
                if any("stage_placement" in i for i in issues)
                else ""
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous JSON failed validation: {'; '.join(issues)}.{stage_hint} "
                        f'Respond with ONLY one valid JSON object whose "id" is "{event_id}".'
                    ),
                }
            )

        raise RuntimeError(
            f"SLM failed to produce a valid Simulacra decision after {config.max_retries + 1} attempts: "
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


def _configure_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
            stream=sys.stderr,
        )


def run_daemon(
    gl: Any,
    db: Path,
    decide: Callable[[Dict[str, Any]], Dict[str, Any]],
    config: IcarusConfig,
    *,
    interval_seconds: int = 300,
    character_id: Optional[str] = None,
    stop_event: Optional[threading.Event] = None,
    max_ticks: Optional[int] = None,
) -> int:
    """Runs the scheduled autonomous heartbeat loop with graceful signal handling."""
    _configure_logging()
    shutdown = stop_event or threading.Event()
    previous_handlers: Dict[int, Any] = {}

    if threading.current_thread() is threading.main_thread():
        def _handle_signal(signum: int, _frame: Any) -> None:
            LOGGER.info(
                json.dumps(
                    {
                        "event": "daemon_signal",
                        "signal": signal.Signals(signum).name,
                    }
                )
            )
            shutdown.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)

    LOGGER.info(
        json.dumps(
            {
                "event": "daemon_start",
                "db": str(db),
                "interval_seconds": interval_seconds,
                "compact": config.compact_request,
                "split_cache": config.split_cache,
                "character_id": character_id,
            }
        )
    )

    ticks = 0
    try:
        while not shutdown.is_set():
            try:
                result = gl.wake_character(
                    db,
                    decide,
                    split_cache=config.split_cache,
                    character_id=character_id,
                )
                print(json.dumps(result, ensure_ascii=False), flush=True)
            except KeyboardInterrupt:
                shutdown.set()
                break
            except Exception as exc:
                LOGGER.warning(
                    json.dumps(
                        {
                            "event": "daemon_wake_error",
                            "error": str(exc),
                        }
                    )
                )

            ticks += 1
            if max_ticks is not None and ticks >= max_ticks:
                break
            if shutdown.wait(timeout=max(0, interval_seconds)):
                break
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        LOGGER.info(json.dumps({"event": "daemon_stop", "ticks": ticks}))

    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Icarus — Simulacra SLM persistent host")
    parser.add_argument("--simulacra-path", type=Path, default=None, help="Path to Simulacra checkout")
    parser.add_argument("--slm-url", default=None, help="OpenAI-compatible SLM endpoint (default: http://127.0.0.1:8080/v1)")
    parser.add_argument("--model", default=None, help="Model name for the SLM endpoint")
    parser.add_argument("--full-request", action="store_true", help="Disable mobile/SLM request compaction")
    parser.add_argument("--split-cache", action="store_true", help="Use Simulacra prompt_cache_split() for KV cache reuse")
    parser.add_argument("--no-stream", action="store_true", help="Use a single non-streaming SLM response")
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

    p_chat = sub.add_parser("chat", help="Interactive terminal chat bound to a persistent Simulacra DB")
    p_chat.add_argument("--db", type=Path, required=True)
    p_chat.add_argument("--character-id", default=None)

    p_daemon = sub.add_parser("daemon", help="Run a scheduled autonomous heartbeat loop")
    p_daemon.add_argument("--db", type=Path, required=True)
    p_daemon.add_argument("--character-id", default=None)
    p_daemon.add_argument("--interval-seconds", type=int, default=300)

    sub.add_parser("health", help="Check whether the configured SLM endpoint is reachable")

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
    if args.no_stream:
        config.streaming = False
    if args.use_grammar:
        config.use_grammar = True

    if args.cmd == "health":
        client = _build_client(config)
        ok = client.health_check()
        print(json.dumps({"ok": ok, "slm_base_url": config.slm_base_url}))
        return 0 if ok else 1

    gl = load_golem_loop(config.simulacra_path)

    if args.cmd == "init":
        try:
            validate_init_files(args.card, args.log)
        except (ValueError, OSError) as exc:
            print(f"Init validation failed: {exc}", file=sys.stderr)
            return 1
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
            try:
                result = gl.wake_character(
                    args.db,
                    decide,
                    event=event,
                    split_cache=config.split_cache,
                    character_id=args.character_id,
                )
            except Exception as exc:
                print(f"\n[WARN] Turn failed: {exc}\n", file=sys.stderr, flush=True)
                continue
            for ev in result.get("events", []):
                reply = ev.get("reply")
                if reply:
                    print(f"\n{format_chat_reply(reply, action=ev.get('action'))}\n")
        return 0

    if args.cmd == "daemon":
        return run_daemon(
            gl,
            args.db,
            decide,
            config,
            interval_seconds=args.interval_seconds,
            character_id=args.character_id,
        )

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
