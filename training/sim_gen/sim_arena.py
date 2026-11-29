#!/usr/bin/env python3
"""
sim_arena.py — Multi-Agent Simulacra / Golem Simulation Driver
==============================================================
Drives isolated `golem_loop.py` SQLite sessions for two characters (plus solo
idle/world/plan wakes) so Codex agents or an OpenAI-compatible teacher model
can generate authentic simulation logs for `export_golem_logs.py`.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_SIMULACRA_DIR = Path(
    os.environ.get("SIMULACRA_PATH", str(Path(__file__).resolve().parents[3] / "Simulacra"))
)


def load_golem_loop(simulacra_dir: Path):
    scripts_dir = simulacra_dir / "scripts"
    if not scripts_dir.is_dir():
        raise FileNotFoundError(f"Simulacra scripts directory not found: {scripts_dir}")
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import golem_loop  # type: ignore
    return golem_loop


def parse_iso_utc(value: Optional[str]) -> datetime:
    if not value:
        return datetime.now(timezone.utc)
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def cmd_init_pair(args, gl) -> int:
    session_dir: Path = args.session_dir
    session_dir.mkdir(parents=True, exist_ok=True)
    db_a = session_dir / "char_a.sqlite3"
    db_b = session_dir / "char_b.sqlite3"
    res_a = gl.initialize_character(db_a, args.card_a, log=args.log_a, idle_seconds=args.idle_seconds)
    res_b = gl.initialize_character(db_b, args.card_b, log=args.log_b, idle_seconds=args.idle_seconds)
    print(json.dumps({"session_dir": str(session_dir), "char_a": res_a, "char_b": res_b}, indent=2))
    return 0


def cmd_enqueue(args, gl) -> int:
    now = parse_iso_utc(args.at)
    stimulus = json.loads(args.stimulus) if args.stimulus else {}
    event: Dict[str, Any] = {"id": args.id, "kind": args.kind, "context": args.context}
    if stimulus:
        event["stimulus"] = stimulus
    if args.host_notes:
        event["host_notes"] = args.host_notes
    if args.at:
        event["at"] = now.isoformat()
    if args.topic:
        event["topic"] = args.topic

    with gl.transaction(args.db) as conn:
        config = gl.runtime_config(conn)
        out = gl.enqueue(conn, event, config["history"], now)
    print(json.dumps(out))
    return 0


def cmd_next_pending(args, gl) -> int:
    now = parse_iso_utc(args.now)
    with gl.transaction(args.db) as conn:
        config = gl.runtime_config(conn)
        status = gl.advance(conn, config, now, allow_idle=not args.no_idle)
        pending = gl.pending_request(conn)
    if pending is None:
        print(json.dumps(status))
    else:
        print(json.dumps(pending, ensure_ascii=False))
    return 0


def cmd_resolve(args, gl) -> int:
    raw = sys.stdin.read() if args.decision == "-" else Path(args.decision).read_text(encoding="utf-8")
    decision = json.loads(raw)
    now = parse_iso_utc(args.now)
    with gl.transaction(args.db) as conn:
        config = gl.runtime_config(conn)
        out = gl.resolve(conn, decision, config["history"], now)
    print(json.dumps(out, ensure_ascii=False))
    return 0


def call_teacher_api(
    api_base: str,
    api_key: str,
    model: str,
    pending: Dict[str, Any],
    temperature: float = 0.7,
) -> Dict[str, Any]:
    """Calls an OpenAI-compatible /chat/completions endpoint to decide a pending Simulacra turn."""
    sys_msg = (
        "You are running a character inside Simulacra/Golem. "
        "Read identity_anchor, body, emotions, maintenance_needs, scene_time, current_goals, recent, goal_guidance, and reply_guidance. "
        "Never invent physiological numbers, never leak framework terminology, never copy 8+ consecutive words from card fields, "
        "never calmly concede under acute stress/arousal, and never assert an emotion contradicting the dominant felt emotion. "
        "Keep host_notes and recalled_memories private unless the character chooses to disclose them. "
        "Respond ONLY with a valid JSON object matching golem_loop.resolve() (id, action, optional reply, "
        "optional appraisal, optional activity, optional plans, optional goal_events, optional motivation_events, "
        "optional learning, optional remember, optional dialect, optional dream, optional notebook). "
        "You may include an optional '_think' string key for private reasoning."
    )
    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": json.dumps(pending, ensure_ascii=False)},
        ],
    }
    req = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Teacher API HTTP {e.code}: {e.read().decode('utf-8', errors='replace')}") from e

    content = data["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        lines = content.splitlines()
        content = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:]).strip()
    return json.loads(content)


def step_and_resolve(gl, db_path: Path, sim_now: datetime, api_base: str, api_key: str, model: str, max_retries: int = 2) -> Optional[Dict[str, Any]]:
    with gl.transaction(db_path) as conn:
        config = gl.runtime_config(conn)
        gl.advance(conn, config, sim_now, allow_idle=True)
        pending = gl.pending_request(conn)
    if pending is None:
        return None

    teacher_packet = gl.decision_context(pending) if hasattr(gl, "decision_context") else pending
    last_err: Optional[Exception] = None
    for _ in range(max_retries + 1):
        try:
            decision = call_teacher_api(api_base, api_key, model, teacher_packet)
            decision["id"] = pending["event"]["id"]
            with gl.transaction(db_path) as conn:
                config = gl.runtime_config(conn)
                gl.resolve(conn, decision, config["history"], sim_now)
            return decision
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Failed to resolve {pending['event']['id']} after retries: {last_err}")


def cmd_run_pair(args, gl) -> int:
    api_key = args.api_key or os.environ.get(args.api_key_env, "") or "lm-studio"
    return run_single_pair(
        gl=gl,
        session_dir=args.session_dir,
        card_a=args.card_a,
        card_b=args.card_b,
        opener=args.opener,
        prefix=args.prefix,
        turns=args.turns,
        turn_minutes=args.turn_minutes,
        start_at=args.start_at,
        api_base=args.api_base,
        api_key=api_key,
        model=args.model,
        host_notes_a=args.host_notes_a,
        world_stimulus=json.loads(args.world_stimulus) if args.world_stimulus else None,
    )


def run_single_pair(
    gl,
    session_dir: Path,
    card_a: Path,
    card_b: Path,
    opener: str,
    prefix: str,
    turns: int,
    turn_minutes: int,
    start_at: str,
    api_base: str,
    api_key: str,
    model: str,
    host_notes_a: str = "",
    world_stimulus: Optional[Dict[str, Any]] = None,
) -> int:
    session_dir.mkdir(parents=True, exist_ok=True)
    db_a = session_dir / "char_a.sqlite3"
    db_b = session_dir / "char_b.sqlite3"
    if not db_a.exists():
        gl.initialize_character(db_a, card_a, idle_seconds=1800)
    if not db_b.exists():
        gl.initialize_character(db_b, card_b, idle_seconds=1800)

    sim_now = parse_iso_utc(start_at)
    # Optional initial world stimulus (e.g., cold/heat/noise/pain) before opening dialogue
    if world_stimulus:
        with gl.transaction(db_a) as conn:
            cfg = gl.runtime_config(conn)
            gl.enqueue(
                conn,
                {"id": f"{prefix}_w00_a", "kind": "world", "context": "Environmental shift.", "stimulus": world_stimulus, "at": sim_now.isoformat()},
                cfg["history"],
                sim_now,
            )
        step_and_resolve(gl, db_a, sim_now, api_base, api_key, model)
        sim_now += timedelta(minutes=1)

    # Seed initial incoming event to char_a
    first_event: Dict[str, Any] = {"id": f"{prefix}_t00_a", "kind": "incoming", "context": opener, "at": sim_now.isoformat()}
    if host_notes_a:
        first_event["host_notes"] = host_notes_a
    with gl.transaction(db_a) as conn:
        cfg = gl.runtime_config(conn)
        gl.enqueue(conn, first_event, cfg["history"], sim_now)

    for turn in range(1, turns + 1):
        active_db, other_db, tag, other_tag = (
            (db_a, db_b, "a", "b") if turn % 2 == 1 else (db_b, db_a, "b", "a")
        )
        decision = step_and_resolve(gl, active_db, sim_now, api_base, api_key, model)
        if decision is None:
            continue
        reply = decision.get("reply", "").strip()
        sim_now += timedelta(minutes=turn_minutes)
        if reply:
            with gl.transaction(other_db) as conn:
                cfg = gl.runtime_config(conn)
                gl.enqueue(
                    conn,
                    {"id": f"{prefix}_t{turn:02d}_{other_tag}", "kind": "incoming", "context": reply, "at": sim_now.isoformat()},
                    cfg["history"],
                    sim_now,
                )
        else:
            sim_now += timedelta(minutes=30)

        if turn % 6 == 0:
            sim_now += timedelta(hours=2)
            step_and_resolve(gl, db_a, sim_now, api_base, api_key, model)
            sim_now += timedelta(minutes=5)
            step_and_resolve(gl, db_b, sim_now, api_base, api_key, model)

    print(json.dumps({"status": "completed", "session_dir": str(session_dir), "turns": turns}))
    return 0


def cmd_batch(args, gl) -> int:
    api_key = args.api_key or os.environ.get(args.api_key_env, "") or "lm-studio"
    cards = sorted(args.cards_dir.glob("*.yaml"))
    if len(cards) < 2:
        print(f"[ERROR] Need at least 2 *.yaml cards in {args.cards_dir}", file=sys.stderr)
        return 1

    scenarios = [json.loads(line) for line in args.scenarios.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not scenarios:
        print(f"[ERROR] No scenarios found in {args.scenarios}", file=sys.stderr)
        return 1

    for idx, sc in enumerate(scenarios, 1):
        card_a = cards[(idx - 1) % len(cards)]
        card_b = cards[(idx * 3) % len(cards)]
        if card_b == card_a:
            card_b = cards[idx % len(cards)]
        sess_dir = args.out_dir / f"sim_{idx:04d}_{card_a.stem}_{card_b.stem}"
        if (sess_dir / "char_a.sqlite3").exists():
            continue
        run_single_pair(
            gl=gl,
            session_dir=sess_dir,
            card_a=card_a,
            card_b=card_b,
            opener=sc["opener"],
            prefix=f"s{idx:04d}",
            turns=sc.get("turns", args.turns),
            turn_minutes=sc.get("turn_minutes", 2),
            start_at=args.start_at,
            api_base=args.api_base,
            api_key=api_key,
            model=args.model,
            host_notes_a=sc.get("host_notes", ""),
            world_stimulus=sc.get("world_stimulus"),
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-agent Simulacra / Golem simulation driver")
    parser.add_argument("--simulacra-dir", type=Path, default=DEFAULT_SIMULACRA_DIR, help="Path to Simulacra checkout")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-pair", help="Initialize two isolated character SQLite DBs in a session directory")
    p_init.add_argument("--session-dir", type=Path, required=True)
    p_init.add_argument("--card-a", type=Path, required=True)
    p_init.add_argument("--card-b", type=Path, required=True)
    p_init.add_argument("--log-a", type=Path, default=None)
    p_init.add_argument("--log-b", type=Path, default=None)
    p_init.add_argument("--idle-seconds", type=int, default=1800)

    p_enq = sub.add_parser("enqueue", help="Queue an incoming, world, or plan event on a character DB")
    p_enq.add_argument("--db", type=Path, required=True)
    p_enq.add_argument("--id", required=True)
    p_enq.add_argument("--kind", choices=["incoming", "world", "plan"], required=True)
    p_enq.add_argument("--context", default="")
    p_enq.add_argument("--stimulus", default="", help="JSON stimulus object")
    p_enq.add_argument("--host-notes", default="")
    p_enq.add_argument("--topic", default="")
    p_enq.add_argument("--at", default="", help="ISO-8601 UTC timestamp")

    p_pend = sub.add_parser("next-pending", help="Advance to --now and emit pending request JSON")
    p_pend.add_argument("--db", type=Path, required=True)
    p_pend.add_argument("--now", default="", help="ISO-8601 UTC timestamp")
    p_pend.add_argument("--no-idle", action="store_true")

    p_res = sub.add_parser("resolve", help="Resolve pending event on a DB from JSON file or stdin (-)")
    p_res.add_argument("--db", type=Path, required=True)
    p_res.add_argument("--decision", required=True, help="Path to decision JSON or '-' for stdin")
    p_res.add_argument("--now", default="", help="ISO-8601 UTC timestamp")

    p_run = sub.add_parser("run-pair", help="Run an automated two-character episode via an OpenAI-compatible teacher API")
    p_run.add_argument("--session-dir", type=Path, required=True)
    p_run.add_argument("--card-a", type=Path, required=True)
    p_run.add_argument("--card-b", type=Path, required=True)
    p_run.add_argument("--opener", required=True, help="Initial scene prompt / incoming line for char_a")
    p_run.add_argument("--prefix", default="ep01")
    p_run.add_argument("--turns", type=int, default=12)
    p_run.add_argument("--turn-minutes", type=int, default=2)
    p_run.add_argument("--start-at", default="", help="ISO-8601 UTC start timestamp (defaults to current UTC time)")
    p_run.add_argument("--api-base", default="http://localhost:1234/v1", help="OpenAI-compatible base URL (LM Studio default: http://localhost:1234/v1)")
    p_run.add_argument("--api-key", default="", help="Optional API key (defaults to env or 'lm-studio')")
    p_run.add_argument("--api-key-env", default="XAI_API_KEY")
    p_run.add_argument("--model", default="local-model")
    p_run.add_argument("--host-notes-a", default="", help="Optional private host_notes for char_a on turn 0")
    p_run.add_argument("--world-stimulus", default="", help="Optional JSON world stimulus for char_a before turn 0")

    p_batch = sub.add_parser("batch", help="Run a scenarios JSONL across a directory of character *.yaml cards")
    p_batch.add_argument("--cards-dir", type=Path, required=True)
    p_batch.add_argument("--scenarios", type=Path, required=True, help="JSONL with {opener, optional host_notes, optional world_stimulus, optional turns}")
    p_batch.add_argument("--out-dir", type=Path, required=True)
    p_batch.add_argument("--turns", type=int, default=12)
    p_batch.add_argument("--start-at", default="")
    p_batch.add_argument("--api-base", default="http://localhost:1234/v1")
    p_batch.add_argument("--api-key", default="")
    p_batch.add_argument("--api-key-env", default="XAI_API_KEY")
    p_batch.add_argument("--model", default="local-model")

    args = parser.parse_args()
    gl = load_golem_loop(args.simulacra_dir)

    if args.cmd == "init-pair":
        return cmd_init_pair(args, gl)
    if args.cmd == "enqueue":
        return cmd_enqueue(args, gl)
    if args.cmd == "next-pending":
        return cmd_next_pending(args, gl)
    if args.cmd == "resolve":
        return cmd_resolve(args, gl)
    if args.cmd == "run-pair":
        return cmd_run_pair(args, gl)
    if args.cmd == "batch":
        return cmd_batch(args, gl)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
