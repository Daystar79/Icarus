#!/usr/bin/env python3
"""Multi-day synthetic life runner for Simulacra / Golem.

Drives pairs of synthetic adult characters through continuous multi-day Golem
lives (wake/dreams, meals, activities, multi-turn conversations, solo idle,
world events, milestones, and overnight sleep) using a genuine accelerated
Golem clock via `../Simulacra/scripts/golem_loop.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = SCRIPT_DIR.parent
REPO_ROOT = TRAINING_DIR.parent

for p in (SCRIPT_DIR, TRAINING_DIR, REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from day_schedule import LifeBeat, build_multi_day_schedule  # noqa: E402
from teachers import PROVIDER_PRESETS, TeacherBackend, load_dotenv  # noqa: E402

DEFAULT_SIMULACRA_DIR = Path(
    os.environ.get("SIMULACRA_PATH", str(REPO_ROOT.parent / "Simulacra"))
)


def load_golem_loop(simulacra_dir: Path = DEFAULT_SIMULACRA_DIR):
    scripts_dir = simulacra_dir / "scripts"
    if not scripts_dir.is_dir():
        raise FileNotFoundError(f"Simulacra scripts directory not found: {scripts_dir}")
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import golem_loop  # type: ignore

    return golem_loop


def parse_iso_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _slugify(card_path: Path, card_data: Dict[str, Any]) -> str:
    cid = card_data.get("character_id")
    if isinstance(cid, str) and cid.strip():
        return cid.strip()
    return card_path.stem.lower()


def _init_character_at(
    gl,
    char_dir: Path,
    card_src: Path,
    character_id: str,
    sim_start: datetime,
    *,
    idle_seconds: int = 3600,
) -> Tuple[Path, Path, Path]:
    """Creates character.yaml, character_log.yaml, and runtime.sqlite3 initialized at sim_start."""
    char_dir.mkdir(parents=True, exist_ok=True)
    local_card = char_dir / "character.yaml"
    local_log = char_dir / "character_log.yaml"
    db_path = char_dir / "runtime.sqlite3"

    if db_path.is_file():
        return db_path, local_card, local_log

    card_data = yaml.safe_load(card_src.read_text(encoding="utf-8"))
    if not isinstance(card_data, dict):
        raise ValueError(f"Invalid card YAML: {card_src}")
    card_data = dict(card_data)
    card_data.setdefault("character_id", character_id)
    local_card.write_text(yaml.safe_dump(card_data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    init_log = {
        "schema_version": 2,
        "revision": 0,
        "updated_at": sim_start.isoformat(timespec="seconds"),
        "character_id": character_id,
        "memories": {"detailed": [], "footnote": [], "dream": []},
        "relational_baselines": {},
        "goal_updates": {},
        "temporary_effects": [],
        "history": [],
    }
    local_log.write_text(yaml.safe_dump(init_log, sort_keys=False, allow_unicode=True), encoding="utf-8")

    args = argparse.Namespace(
        card=local_card,
        log=local_log,
        slug=None,
        idle_seconds=idle_seconds,
        import_history=None,
        history_at=None,
        character_id=character_id,
    )
    with gl.transaction(db_path) as conn:
        gl.setup(conn, args, sim_start)

    return db_path, local_card, local_log


def _append_think(trace_path: Path, event_id: str, character_id: str, think: str) -> None:
    if not think:
        return
    rec = {"event_id": event_id, "character_id": character_id, "think": think}
    with trace_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _drain_pending(
    gl,
    db_path: Path,
    character_id: str,
    sim_now: datetime,
    teacher: TeacherBackend,
    trace_path: Path,
    *,
    day_index: int,
    phase_hint: str = "",
    allow_idle: bool = False,
    max_events: int = 4,
    max_retries: int = 3,
) -> List[Dict[str, Any]]:
    """Advances the Golem loop at sim_now and resolves ready events via the teacher."""
    resolved_decisions: List[Dict[str, Any]] = []

    for step in range(max_events):
        with gl.transaction(db_path) as conn:
            config = gl.runtime_config(conn)
            pending = gl.pending_request(conn)
            if pending is None:
                adv = gl.advance(conn, config, sim_now, allow_idle=(allow_idle and step == 0))
                if adv.get("status") in ("idle", "ended", "deleted"):
                    break
                pending = gl.pending_request(conn)
        if pending is None:
            break

        event_id = pending["event"]["id"]
        packet = gl.decision_context(pending) if hasattr(gl, "decision_context") else pending
        retry_feedback: Optional[str] = None
        last_err: Optional[Exception] = None

        event_kind = str((pending.get("event") or {}).get("kind") or "")
        for attempt in range(max_retries + 1):
            try:
                raw_decision = teacher.decide_turn(
                    packet,
                    phase_hint=phase_hint,
                    day_index=day_index,
                    retry_feedback=retry_feedback,
                )
                decision = dict(raw_decision)
                think_text = ""
                if isinstance(decision.get("_think"), str):
                    think_text = decision.pop("_think").strip()

                if attempt < max_retries:
                    if not think_text:
                        raise ValueError(
                            "Missing required '_think' string (1-3 sentences of private in-character arbitration). "
                            "Include '_think' in your JSON."
                        )
                    if event_kind == "incoming":
                        app = decision.get("appraisal")
                        if not isinstance(app, dict) or not app:
                            raise ValueError(
                                "Incoming social turns must include a non-empty 'appraisal' object with integer scores "
                                "0..100 for relevant keys (interest, attraction, disgust, unease, uncertainty)."
                            )

                decision["id"] = event_id
                decision.setdefault("character_id", character_id)
                if "body_check" not in decision or not isinstance(decision["body_check"], dict):
                    decision["body_check"] = {"ate": False, "slept": False, "sensation": "none"}

                with gl.transaction(db_path) as conn:
                    config = gl.runtime_config(conn)
                    res = gl.resolve(conn, decision, config["history"], sim_now)
                if res.get("remembered"):
                    with gl.transaction(db_path) as conn:
                        gl.flush_memory_log(conn)
                if think_text:
                    _append_think(trace_path, event_id, character_id, think_text)
                resolved_decisions.append(decision)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                retry_feedback = str(exc)

        if last_err is not None:
            raise RuntimeError(
                f"[{character_id}] Failed to resolve event {event_id} after {max_retries + 1} attempts: {last_err}"
            )

    return resolved_decisions


def _generate_beat_prompt_with_retry(
    teacher: TeacherBackend,
    *,
    speaker_name: str,
    listener_name: str,
    day_index: int,
    phase: str,
    scene_time_str: str,
    seed_hint: str,
    topic: str,
    recent_summary: str,
    max_retries: int = 3,
) -> Dict[str, str]:
    """Retries transient teacher failures on beat-prompt generation, falling back to seed_hint."""
    for _ in range(max_retries + 1):
        try:
            out = teacher.generate_beat_prompt(
                speaker_name=speaker_name,
                listener_name=listener_name,
                day_index=day_index,
                phase=phase,
                scene_time_str=scene_time_str,
                seed_hint=seed_hint,
                recent_summary=recent_summary,
            )
            text = str(out.get("text") or "").strip()
            out_topic = str(out.get("topic") or "").strip()
            if text:
                return {"text": text, "topic": out_topic or topic}
        except Exception:  # noqa: BLE001
            continue
    return {"text": seed_hint, "topic": topic}


def _lookup_existing_event(gl, db_path: Path, event_id: str) -> Optional[Dict[str, Any]]:
    """Returns stored status/input/decision if event_id already exists in Golem's SQLite DB."""
    if not db_path.is_file():
        return None
    with gl.transaction(db_path) as conn:
        row = conn.execute(
            "SELECT status, input, decision FROM events WHERE id = ?",
            (event_id,),
        ).fetchone()
    if row is None:
        return None
    status = str(row[0] or "")
    try:
        inp = json.loads(row[1]) if row[1] else {}
    except Exception:  # noqa: BLE001
        inp = {}
    try:
        dec = json.loads(row[2]) if row[2] else None
    except Exception:  # noqa: BLE001
        dec = None
    return {"status": status, "input": inp, "decision": dec}


def _enqueue_event(gl, db_path: Path, event: Dict[str, Any], sim_now: datetime) -> None:
    if _lookup_existing_event(gl, db_path, str(event["id"])) is not None:
        return
    with gl.transaction(db_path) as conn:
        config = gl.runtime_config(conn)
        gl.enqueue(conn, event, config["history"], sim_now)


@dataclass
class LifeRunResult:
    life_id: str
    life_dir: Path
    status: str  # completed | skipped | failed
    days: int
    beats_completed: int
    turns_resolved: int
    elapsed_sec: float = 0.0
    error: str = ""


def run_pair_life(
    gl,
    *,
    life_id: str,
    life_dir: Path,
    card_a_path: Path,
    card_b_path: Path,
    teacher: TeacherBackend,
    days: int = 7,
    turns_per_exchange: int = 4,
    start_at: Optional[datetime] = None,
    seed: int = 42,
    max_retries: int = 3,
    force: bool = False,
) -> LifeRunResult:
    """Runs or resumes one continuous multi-day Golem life for two synthetic characters."""
    t0 = time.monotonic()
    complete_marker = life_dir / "_complete.json"
    state_path = life_dir / "life_state.json"

    if complete_marker.is_file() and not force:
        meta = json.loads(complete_marker.read_text(encoding="utf-8"))
        return LifeRunResult(
            life_id=life_id,
            life_dir=life_dir,
            status="skipped",
            days=int(meta.get("days", days)),
            beats_completed=int(meta.get("beats_completed", 0)),
            turns_resolved=int(meta.get("turns_resolved", 0)),
        )

    if force and life_dir.exists():
        shutil.rmtree(life_dir)
    life_dir.mkdir(parents=True, exist_ok=True)

    card_a = yaml.safe_load(card_a_path.read_text(encoding="utf-8"))
    card_b = yaml.safe_load(card_b_path.read_text(encoding="utf-8"))
    cid_a = _slugify(card_a_path, card_a)
    cid_b = _slugify(card_b_path, card_b)
    name_a = card_a.get("call_name") or card_a.get("name") or cid_a
    name_b = card_b.get("call_name") or card_b.get("name") or cid_b

    sim_start = (start_at or datetime(2026, 11, 1, 7, 0, tzinfo=timezone.utc)).astimezone(timezone.utc)
    beats = build_multi_day_schedule(
        card_a,
        card_b,
        days=days,
        start_at=sim_start,
        seed=seed,
        turns_per_exchange=turns_per_exchange,
    )

    db_a, _, _ = _init_character_at(gl, life_dir / cid_a, card_a_path, cid_a, sim_start)
    db_b, _, _ = _init_character_at(gl, life_dir / cid_b, card_b_path, cid_b, sim_start)
    trace_path = life_dir / "think_trace.jsonl"

    # Load resumable state if present
    next_beat_idx = 0
    turns_resolved = 0
    recent_log: List[str] = []
    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        next_beat_idx = int(st.get("next_beat_idx", 0))
        turns_resolved = int(st.get("turns_resolved", 0))
        recent_log = list(st.get("recent_log", []))[-16:]

    def _save_state(idx: int) -> None:
        state_path.write_text(
            json.dumps(
                {
                    "life_id": life_id,
                    "days": days,
                    "card_a": str(card_a_path),
                    "card_b": str(card_b_path),
                    "character_a": cid_a,
                    "character_b": cid_b,
                    "next_beat_idx": idx,
                    "total_beats": len(beats),
                    "turns_resolved": turns_resolved,
                    "recent_log": recent_log[-16:],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    try:
        for beat in beats[next_beat_idx:]:
            sim_now = parse_iso_utc(beat.at_iso)
            recent_summary = "\n".join(recent_log[-10:])

            if beat.phase == "wake":
                # Drain overnight sleep completion / morning wake for both characters
                for db, cid in ((db_a, cid_a), (db_b, cid_b)):
                    decs = _drain_pending(
                        gl, db, cid, sim_now, teacher, trace_path,
                        day_index=beat.day_index, phase_hint="wake", allow_idle=True,
                        max_retries=max_retries,
                    )
                    turns_resolved += len(decs)

            elif beat.phase == "solo_idle":
                for db, cid in ((db_a, cid_a), (db_b, cid_b)):
                    decs = _drain_pending(
                        gl, db, cid, sim_now, teacher, trace_path,
                        day_index=beat.day_index, phase_hint="solo_idle", allow_idle=True,
                        max_retries=max_retries,
                    )
                    turns_resolved += len(decs)

            elif beat.phase == "world":
                targets = [(db_a, cid_a)] if beat.target == "a" else [(db_b, cid_b)] if beat.target == "b" else [(db_a, cid_a), (db_b, cid_b)]
                for db, cid in targets:
                    ev: Dict[str, Any] = {
                        "id": f"{life_id}-d{beat.day_index}-b{beat.beat_index}-{cid}-world",
                        "kind": "world",
                        "context": beat.seed_hint,
                        "topic": beat.topic,
                        "at": sim_now.isoformat(),
                    }
                    if beat.world_stimulus:
                        ev["stimulus"] = dict(beat.world_stimulus)
                    _enqueue_event(gl, db, ev, sim_now)
                    decs = _drain_pending(
                        gl, db, cid, sim_now, teacher, trace_path,
                        day_index=beat.day_index, phase_hint="world", allow_idle=False,
                        max_retries=max_retries,
                    )
                    turns_resolved += len(decs)

            elif beat.phase == "meal":
                for db, cid in ((db_a, cid_a), (db_b, cid_b)):
                    ev = {
                        "id": f"{life_id}-d{beat.day_index}-b{beat.beat_index}-{cid}-meal",
                        "kind": "world",
                        "context": beat.seed_hint,
                        "topic": beat.topic,
                        "at": sim_now.isoformat(),
                    }
                    _enqueue_event(gl, db, ev, sim_now)
                    decs = _drain_pending(
                        gl, db, cid, sim_now, teacher, trace_path,
                        day_index=beat.day_index, phase_hint="meal", allow_idle=False,
                        max_retries=max_retries,
                    )
                    turns_resolved += len(decs)

            elif beat.phase in ("exchange", "milestone"):
                # Alternate who opens on even/odd days
                if beat.day_index % 2 == 1:
                    first_db, first_cid, first_name = db_a, cid_a, name_a
                    second_db, second_cid, second_name = db_b, cid_b, name_b
                else:
                    first_db, first_cid, first_name = db_b, cid_b, name_b
                    second_db, second_cid, second_name = db_a, cid_a, name_a

                t0_id = f"{life_id}-d{beat.day_index}-b{beat.beat_index}-t0-{first_cid}"
                existing_t0 = _lookup_existing_event(gl, first_db, t0_id)
                if existing_t0 is not None and str((existing_t0.get("input") or {}).get("text") or "").strip():
                    current_text = str(existing_t0["input"]["text"]).strip()
                    current_topic = str(existing_t0["input"].get("topic") or beat.topic)
                else:
                    prompt_out = _generate_beat_prompt_with_retry(
                        teacher,
                        speaker_name=second_name,
                        listener_name=first_name,
                        day_index=beat.day_index,
                        phase=beat.phase,
                        scene_time_str=sim_now.strftime("%A %H:%M"),
                        seed_hint=beat.seed_hint,
                        topic=beat.topic,
                        recent_summary=recent_summary,
                        max_retries=max_retries,
                    )
                    current_text = prompt_out["text"]
                    current_topic = prompt_out["topic"] or beat.topic
                turn_now = sim_now

                for t_idx in range(beat.turns):
                    if t_idx % 2 == 0:
                        rx_db, rx_cid, rx_name, tx_name = first_db, first_cid, first_name, second_name
                    else:
                        rx_db, rx_cid, rx_name, tx_name = second_db, second_cid, second_name, first_name

                    event_id = f"{life_id}-d{beat.day_index}-b{beat.beat_index}-t{t_idx}-{rx_cid}"
                    existing = _lookup_existing_event(gl, rx_db, event_id)
                    if existing is not None and existing["status"] == "resolved":
                        dec = existing.get("decision") or {}
                        reply = dec.get("reply", "").strip() if isinstance(dec.get("reply"), str) else ""
                        if reply:
                            log_line = f"Day {beat.day_index} {rx_name}: {reply[:180]}"
                            if log_line not in recent_log:
                                recent_log.append(log_line)
                            current_text = reply
                        else:
                            break
                        turn_now = turn_now + timedelta(minutes=beat.turn_gap_minutes)
                        continue

                    ev = {
                        "id": event_id,
                        "kind": "incoming",
                        "text": current_text,
                        "context": f"{tx_name}: {current_text}",
                        "relationship_target": tx_name,
                        "topic": current_topic,
                        "at": turn_now.isoformat(),
                    }
                    _enqueue_event(gl, rx_db, ev, turn_now)
                    decs = _drain_pending(
                        gl, rx_db, rx_cid, turn_now, teacher, trace_path,
                        day_index=beat.day_index,
                        phase_hint=beat.phase if t_idx >= beat.turns - 2 else "exchange",
                        allow_idle=False,
                        max_retries=max_retries,
                    )
                    turns_resolved += len(decs)

                    reply = ""
                    for d in reversed(decs):
                        if isinstance(d.get("reply"), str) and d["reply"].strip():
                            reply = d["reply"].strip()
                            break
                    if reply:
                        recent_log.append(f"Day {beat.day_index} {rx_name}: {reply[:180]}")
                        current_text = reply
                    else:
                        break
                    turn_now = turn_now + timedelta(minutes=beat.turn_gap_minutes)

            elif beat.phase == "sleep":
                # Brief goodnight exchange + sleep onset for both characters
                for rx_db, rx_cid, tx_name in ((db_a, cid_a, name_b), (db_b, cid_b, name_a)):
                    ev = {
                        "id": f"{life_id}-d{beat.day_index}-b{beat.beat_index}-{rx_cid}-sleep",
                        "kind": "incoming",
                        "text": "Getting late here—heading to bed soon. Goodnight.",
                        "context": f"{tx_name}: Getting late here—heading to bed soon. Goodnight.",
                        "relationship_target": tx_name,
                        "topic": beat.topic,
                        "at": sim_now.isoformat(),
                    }
                    _enqueue_event(gl, rx_db, ev, sim_now)
                    decs = _drain_pending(
                        gl, rx_db, rx_cid, sim_now, teacher, trace_path,
                        day_index=beat.day_index, phase_hint="sleep", allow_idle=False,
                        max_retries=max_retries,
                    )
                    turns_resolved += len(decs)
                    sim_now = sim_now + timedelta(minutes=2)

            _save_state(beat.beat_index + 1)
            next_beat_idx = beat.beat_index + 1

        elapsed = round(time.monotonic() - t0, 2)
        complete_marker.write_text(
            json.dumps(
                {
                    "life_id": life_id,
                    "days": days,
                    "beats_completed": len(beats),
                    "turns_resolved": turns_resolved,
                    "provider": teacher.provider,
                    "model": teacher.model,
                    "elapsed_sec": elapsed,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return LifeRunResult(
            life_id=life_id,
            life_dir=life_dir,
            status="completed",
            days=days,
            beats_completed=len(beats),
            turns_resolved=turns_resolved,
            elapsed_sec=elapsed,
        )
    except Exception as exc:  # noqa: BLE001
        return LifeRunResult(
            life_id=life_id,
            life_dir=life_dir,
            status="failed",
            days=days,
            beats_completed=next_beat_idx,
            turns_resolved=turns_resolved,
            elapsed_sec=round(time.monotonic() - t0, 2),
            error=str(exc),
        )


def collect_cards(cards_dirs: Sequence[Path], exclude_stems: Sequence[str] = ()) -> List[Path]:
    excluded = {s.strip().lower() for s in exclude_stems if s.strip()}
    found: List[Path] = []
    for d in cards_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.yaml")):
            if p.stem.lower() in excluded:
                continue
            found.append(p)
    return found


def build_pair_schedule(cards: Sequence[Path], *, max_pairs: Optional[int], seed: int) -> List[Tuple[Path, Path]]:
    if len(cards) < 2:
        raise ValueError("Need at least 2 synthetic character cards to build life pairs")
    rng = random.Random(seed)
    shuffled = list(cards)
    rng.shuffle(shuffled)
    pairs: List[Tuple[Path, Path]] = []
    for i in range(0, len(shuffled) - 1, 2):
        pairs.append((shuffled[i], shuffled[i + 1]))
    if max_pairs is not None and max_pairs >= 0:
        pairs = pairs[:max_pairs]
    return pairs


def main(argv: Optional[Sequence[str]] = None) -> int:
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run continuous multi-day synthetic Golem lives.")
    parser.add_argument("--provider", choices=sorted(PROVIDER_PRESETS), default="agy-cli")
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--cards-dir",
        type=Path,
        action="append",
        default=[],
        help="Directory of synthetic character cards (repeatable; defaults to training/sim_gen/cards)",
    )
    parser.add_argument(
        "--exclude-cards",
        default="",
        help="Comma-separated card stems to hold out from training life generation",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runtime" / "life_runs")
    parser.add_argument("--days", type=int, default=7, help="Simulated days per life run")
    parser.add_argument("--turns-per-exchange", type=int, default=4, help="Base turns per midday/evening exchange")
    parser.add_argument("--max-pairs", type=int, default=None, help="Cap number of character pairs to run")
    parser.add_argument("--workers", type=int, default=1, help="Parallel life workers")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--force", action="store_true", help="Restart completed lives from Day 1")
    parser.add_argument("--dry-run", action="store_true", help="Print planned pairs and beat counts without running")
    parser.add_argument("--simulacra-dir", type=Path, default=DEFAULT_SIMULACRA_DIR)
    args = parser.parse_args(argv)

    cards_dirs = args.cards_dir or [REPO_ROOT / "training" / "sim_gen" / "cards"]
    exclude_stems = [s for s in args.exclude_cards.split(",") if s.strip()]
    cards = collect_cards(cards_dirs, exclude_stems=exclude_stems)
    pairs = build_pair_schedule(cards, max_pairs=args.max_pairs, seed=args.seed)

    if args.dry_run:
        plan = []
        for idx, (ca, cb) in enumerate(pairs, 1):
            plan.append(
                {
                    "life_id": f"life_{idx:03d}_{ca.stem}__{cb.stem}",
                    "card_a": str(ca),
                    "card_b": str(cb),
                    "days": args.days,
                }
            )
        print(json.dumps({"provider": args.provider, "pairs": len(plan), "plan": plan}, indent=2))
        return 0

    gl = load_golem_loop(args.simulacra_dir)
    teacher = TeacherBackend(
        args.provider,
        model=args.model,
        api_base=args.api_base,
        api_key=args.api_key,
        timeout=args.timeout,
    )

    jobs = [
        (
            f"life_{idx:03d}_{ca.stem}__{cb.stem}",
            args.out_dir / f"life_{idx:03d}_{ca.stem}__{cb.stem}",
            ca,
            cb,
            args.seed + idx * 17,
        )
        for idx, (ca, cb) in enumerate(pairs, 1)
    ]

    results: List[LifeRunResult] = []
    if args.workers <= 1:
        for life_id, life_dir, ca, cb, lseed in jobs:
            res = run_pair_life(
                gl,
                life_id=life_id,
                life_dir=life_dir,
                card_a_path=ca,
                card_b_path=cb,
                teacher=teacher,
                days=args.days,
                turns_per_exchange=args.turns_per_exchange,
                seed=lseed,
                max_retries=args.max_retries,
                force=args.force,
            )
            results.append(res)
            print(
                f"[{res.status.upper()}] {res.life_id}: days={res.days}, beats={res.beats_completed}, "
                f"turns={res.turns_resolved}, elapsed={res.elapsed_sec}s"
                + (f" err={res.error}" if res.error else ""),
                flush=True,
            )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    run_pair_life,
                    gl,
                    life_id=life_id,
                    life_dir=life_dir,
                    card_a_path=ca,
                    card_b_path=cb,
                    teacher=teacher,
                    days=args.days,
                    turns_per_exchange=args.turns_per_exchange,
                    seed=lseed,
                    max_retries=args.max_retries,
                    force=args.force,
                )
                for life_id, life_dir, ca, cb, lseed in jobs
            ]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                results.append(res)
                print(
                    f"[{res.status.upper()}] {res.life_id}: days={res.days}, beats={res.beats_completed}, "
                    f"turns={res.turns_resolved}, elapsed={res.elapsed_sec}s"
                    + (f" err={res.error}" if res.error else ""),
                    flush=True,
                )

    failed = [r for r in results if r.status == "failed"]
    print(
        json.dumps(
            {
                "total": len(results),
                "completed": sum(1 for r in results if r.status == "completed"),
                "skipped": sum(1 for r in results if r.status == "skipped"),
                "failed": len(failed),
                "turns_resolved": sum(r.turns_resolved for r in results),
            },
            indent=2,
        )
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
