#!/usr/bin/env python3
"""
export_golem_logs.py — Export Simulacra SQLite logs to SFT JSONL
================================================================
Reads `resolved` events from one or more Simulacra SQLite databases
(including auto-compacted `request_archive` entries) and writes validated
`sim_decide` training records to `training_data/*.jsonl`.

Supports mobile compaction (`--compact-ratio`, default 0.80), which strips
static `enforcement_rules` / `reply_guidance` boilerplate from most requests
while preserving full payloads on the remainder.
"""

import argparse
import copy
import json
import os
import random
import sqlite3
import sys
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import prepare_dataset  # noqa: E402

DEFAULT_SIMULACRA_DIR = Path(
    os.environ.get("SIMULACRA_PATH", str(Path(__file__).resolve().parents[3] / "Simulacra"))
)

SYSTEM_PROMPT_COMPACT = (
    "You are the Simulacra cognitive decision engine. "
    "Always obey packet_tiers.must_respect even under context pressure. "
    "Read identity_anchor, voice_contract, voice_guidance, body, emotions, maintenance_needs, "
    "pressing_needs, scene_time, decision_residue, reading, reading_shelf, behavior_context, and recent context. "
    "In constrained deliberation (constrained_deliberative / voice_guidance.active_mode == 'constrained'), keep choosing without calm concession, stay under the constrained word cap, and use at most 2 marked opening lines. "
    "Never invent physiological numbers or leak engine/hormone jargon. Output a single valid Simulacra resolve() JSON object "
    "matching event.id with required body_check (and optional leading [THINK]...[/THINK] reasoning)."
)

SYSTEM_PROMPT_FULL = (
    "You are the Simulacra cognitive decision engine. "
    "Always obey packet_tiers.must_respect even under context pressure. "
    "Start from identity_anchor (voice, hard_bans, conversational_stance, cognitive_bias, cognitive_gift) and voice_contract. "
    "Use body, emotions, tick.psychosomatic_snapshot, maintenance_needs, pressing_needs, body_echo, decision_residue, reading, reading_shelf, and behavior_context as ground truth—never invent bodily numbers. "
    "Keep host_notes and recalled_memories private unless this character has reason to disclose them. "
    "Obey voice_guidance (including constrained deliberation caps and non-concession), behavior_guidance, goal_guidance, and reply_guidance. Output a single valid Simulacra resolve() JSON object "
    "matching event.id with required body_check (and optional leading [THINK]...[/THINK] reasoning)."
)

STATIC_GUIDANCE_KEYS = (
    "identity_first_rule",
    "enforcement_rules",
    "body_pressure_is_not_an_action_order",
    "avoid_automatic_echo_or_repetition",
)


def load_decision_context_projector(simulacra_dir: Path) -> Optional[Callable[[Dict[str, Any]], Dict[str, Any]]]:
    """Loads Simulacra's golem_loop.decision_context() so exports match live wake_character() packets."""
    scripts_dir = simulacra_dir / "scripts"
    if not scripts_dir.is_dir():
        return None
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    try:
        import golem_loop  # type: ignore
        return getattr(golem_loop, "decision_context", None)
    except Exception:  # noqa: BLE001
        return None


def compact_request(req: Dict[str, Any]) -> Dict[str, Any]:
    """Strips static instruction boilerplate for fast mobile prefill while keeping live state."""
    out = copy.deepcopy(req)
    out.pop("reply_guidance", None)
    bg = out.get("behavior_guidance")
    if isinstance(bg, dict):
        for key in STATIC_GUIDANCE_KEYS:
            bg.pop(key, None)
        if not bg:
            out.pop("behavior_guidance", None)
    return out


def collect_db_paths(dbs: List[Path], db_dirs: List[Path]) -> List[Path]:
    found: List[Path] = []
    seen = set()
    for p in dbs:
        rp = p.resolve()
        if rp.is_file() and rp not in seen:
            seen.add(rp)
            found.append(rp)
    for d in db_dirs:
        if d.is_dir():
            for p in sorted(d.rglob("*.sqlite3")):
                rp = p.resolve()
                if rp.is_file() and rp not in seen:
                    seen.add(rp)
                    found.append(rp)
    return found


def export_database(
    db_path: Path,
    rng: random.Random,
    compact_ratio: float,
    *,
    packet_format: str = "decision_context",
    projector: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> tuple[List[Dict[str, Any]], int]:
    """Extracts and validates resolved events from one Golem SQLite database."""
    records: List[Dict[str, Any]] = []
    rejected = 0

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        has_archive = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='request_archive'"
            ).fetchone()
            is not None
        )
        if has_archive:
            rows = conn.execute(
                "SELECT e.id, e.request, a.compressed AS archived_request, e.decision "
                "FROM events e "
                "LEFT JOIN request_archive a ON a.event_id = e.id "
                "WHERE e.status = 'resolved' AND (a.compressed IS NOT NULL OR e.request IS NOT NULL) "
                "AND e.decision IS NOT NULL "
                "ORDER BY e.due, e.rowid"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, request, NULL AS archived_request, decision FROM events "
                "WHERE status = 'resolved' AND request IS NOT NULL AND decision IS NOT NULL "
                "ORDER BY due, rowid"
            ).fetchall()
    finally:
        conn.close()

    for row in rows:
        try:
            archived = row["archived_request"]
            raw_req = zlib.decompress(archived).decode("utf-8") if archived is not None else row["request"]
            req = json.loads(raw_req)
            dec = json.loads(row["decision"])
        except (json.JSONDecodeError, zlib.error, UnicodeDecodeError):
            rejected += 1
            continue

        if not isinstance(req, dict) or not isinstance(dec, dict):
            rejected += 1
            continue

        # Preserve optional private reasoning if stored separately by a host, without leaking it into decision JSON
        think_text: Optional[str] = None
        if isinstance(dec.get("_think"), str):
            dec = dict(dec)
            think_text = dec.pop("_think").strip()

        base_req = req
        if packet_format == "decision_context" and projector is not None and "tick" in req:
            try:
                base_req = projector(req)
            except Exception:  # noqa: BLE001
                base_req = req

        use_compact = rng.random() < compact_ratio
        user_req = compact_request(base_req) if use_compact else base_req
        sys_prompt = SYSTEM_PROMPT_COMPACT if use_compact else SYSTEM_PROMPT_FULL

        assistant_content = json.dumps(dec, ensure_ascii=False)
        if think_text:
            assistant_content = f"[THINK]{think_text}[/THINK]{assistant_content}"

        char_id = (req.get("identity_anchor") or {}).get("character_id") or (req.get("identity_anchor") or {}).get("name") or db_path.stem
        event_kind = (req.get("event") or {}).get("kind", "unknown")

        sample = {
            "task": "sim_decide",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(user_req, ensure_ascii=False)},
                {"role": "assistant", "content": assistant_content},
            ],
            "meta": {
                "source_db": db_path.name,
                "character": char_id,
                "event_id": row["id"],
                "event_kind": event_kind,
                "compact": use_compact,
                "packet_format": "decision_context" if base_req is not req else "raw",
            },
        }

        issues = prepare_dataset.validate_simulacra_sample(sample)
        if issues:
            rejected += 1
            print(f"[REJECT] {db_path.name} event={row['id']}: {', '.join(issues)}")
            continue

        records.append(sample)

    return records, rejected


def main() -> int:
    parser = argparse.ArgumentParser(description="Export resolved golem_loop SQLite events to sim_decide JSONL")
    parser.add_argument("--db", type=Path, action="append", default=[], help="Path to a character .sqlite3 database (repeatable)")
    parser.add_argument("--db-dir", type=Path, action="append", default=[], help="Directory to scan recursively for *.sqlite3 (repeatable)")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "training_data" / "golem_logs.jsonl", help="Output JSONL path")
    parser.add_argument("--simulacra-dir", type=Path, default=DEFAULT_SIMULACRA_DIR, help="Path to Simulacra checkout for decision_context projection")
    parser.add_argument("--packet-format", choices=["decision_context", "raw"], default="decision_context", help="Project requests via golem_loop.decision_context() to match live wake_character() (default: decision_context)")
    parser.add_argument("--compact-ratio", type=float, default=0.80, help="Fraction of records with static boilerplate stripped for phone prefill (default: 0.80)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for compact vs full split")
    args = parser.parse_args()

    db_paths = collect_db_paths(args.db, args.db_dir)
    if not db_paths:
        print("[ERROR] No .sqlite3 databases found. Pass --db or --db-dir.")
        return 1

    projector = (
        load_decision_context_projector(args.simulacra_dir)
        if args.packet_format == "decision_context"
        else None
    )
    if args.packet_format == "decision_context" and projector is None:
        print(f"[WARN] Could not load golem_loop.decision_context from {args.simulacra_dir}; falling back to raw requests.")

    rng = random.Random(args.seed)
    all_records: List[Dict[str, Any]] = []
    total_rejected = 0

    for db_path in db_paths:
        recs, rej = export_database(
            db_path,
            rng,
            args.compact_ratio,
            packet_format=args.packet_format,
            projector=projector,
        )
        all_records.extend(recs)
        total_rejected += rej
        print(f"[*] {db_path}: exported {len(recs)} records ({rej} rejected)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[DONE] Wrote {len(all_records)} sim_decide records to {args.out} (total rejected: {total_rejected})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
