#!/usr/bin/env python3
"""Export completed multi-day synthetic life SQLite DBs to SFT JSONL.

Reads `runtime/life_runs/**/runtime.sqlite3`, projects stored requests through
`golem_loop.decision_context()` (matching live `wake_character()`), re-attaches
optional sidecar `[THINK]...[/THINK]` traces from `think_trace.jsonl`, applies
optional mobile compaction (`--compact-ratio`), and prints life-shape telemetry.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sqlite3
import sys
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = SCRIPT_DIR.parent
REPO_ROOT = TRAINING_DIR.parent

for p in (SCRIPT_DIR, TRAINING_DIR, REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

DEFAULT_SIMULACRA_DIR = Path(
    os.environ.get("SIMULACRA_PATH", str(REPO_ROOT.parent / "Simulacra"))
)

SYSTEM_PROMPT_COMPACT = (
    "You are the Simulacra cognitive decision engine. "
    "Always obey packet_tiers.must_respect even under context pressure. "
    "Read identity_anchor, voice_contract, voice_guidance, body, emotions, maintenance_needs, "
    "pressing_needs, scene_time, decision_residue, reading, reading_shelf, behavior_context, "
    "world, attention, initiative_result, and recent context. "
    "Never invent physiological numbers or leak engine/hormone jargon. Output a single valid Simulacra resolve() JSON object "
    "(no [THINK]/<think> tags) containing: "
    'required "body_check" ({"ate": bool, "slept": bool, "sensation": "none"|"felt"}); '
    '"presentation" FIRST on incoming turns with optional separate "does", "emotion", "tell", and "says" fields '
    '(plain text, no asterisks, omit unused fields, never emit "none"/"n/a"/"null"; silent beats allowed; never emit "says" on behavior_timer turns); '
    'and optional "appraisal" (0..100 for interest/attraction/disgust/unease/uncertainty), '
    '"outcome", "experience", "activity", "behavior" (including tool_call/opportunity/expectation when offered), '
    '"focus" (exact ID from attention.available, "activity:<id>" for a started activity, or null; omit to keep current), '
    '"need_deferral", "goal_events", "motivation_events", "plans", '
    '"learning", "remember", "dialect", "dream", "notebook".'
)

SYSTEM_PROMPT_FULL = (
    "You are the Simulacra cognitive decision engine. "
    "Always obey packet_tiers.must_respect even under context pressure. "
    "Start from identity_anchor (voice, hard_bans, conversational_stance, cognitive_bias, cognitive_gift, cultural_bias, depth_of_knowledge, history_anchors, physical) and voice_contract. "
    "Use body, emotions, tick.psychosomatic_snapshot, maintenance_needs, pressing_needs, body_echo, decision_residue, "
    "reading, reading_shelf, behavior_context, world, attention, and initiative_result as ground truth—never invent bodily numbers. "
    "Keep host_notes and recalled_memories private unless this character has reason to disclose them. "
    "Obey voice_guidance, behavior_guidance, goal_guidance, and reply_guidance. Output a single valid Simulacra resolve() JSON object "
    "(no [THINK]/<think> tags) containing: "
    'required "body_check" ({"ate": bool, "slept": bool, "sensation": "none"|"felt"}); '
    '"presentation" FIRST on incoming turns with optional separate "does", "emotion", "tell", and "says" fields '
    '(plain text, no asterisks, omit unused fields, never emit "none"/"n/a"/"null"; silent beats allowed; never emit "says" on behavior_timer turns); '
    'and optional "appraisal" (0..100 for interest/attraction/disgust/unease/uncertainty), '
    '"outcome", "experience", "activity", "behavior" (including tool_call/opportunity/expectation when offered), '
    '"focus" (exact ID from attention.available, "activity:<id>" for a started activity, or null; omit to keep current), '
    '"need_deferral", "goal_events", "motivation_events", "plans", '
    '"learning", "remember", "dialect", "dream", "notebook".'
)

STATIC_GUIDANCE_KEYS = (
    "identity_first_rule",
    "enforcement_rules",
    "body_pressure_is_not_an_action_order",
    "avoid_automatic_echo_or_repetition",
)


def load_projector(simulacra_dir: Path) -> Optional[Callable[[Dict[str, Any]], Dict[str, Any]]]:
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
    out = copy.deepcopy(req)
    out.pop("reply_guidance", None)
    bg = out.get("behavior_guidance")
    if isinstance(bg, dict):
        for key in STATIC_GUIDANCE_KEYS:
            bg.pop(key, None)
        if not bg:
            out.pop("behavior_guidance", None)
    return out


def _load_think_map(life_dir: Path) -> Dict[Tuple[str, str], str]:
    trace_path = life_dir / "think_trace.jsonl"
    mapping: Dict[Tuple[str, str], str] = {}
    if not trace_path.is_file():
        return mapping
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        eid = obj.get("event_id")
        cid = obj.get("character_id")
        think = obj.get("think")
        if isinstance(eid, str) and isinstance(cid, str) and isinstance(think, str) and think.strip():
            mapping[(cid, eid)] = think.strip()
    return mapping


def export_life_runs(
    runs_dir: Path,
    *,
    compact_ratio: float = 0.75,
    seed: int = 42,
    include_think: bool = True,
    completed_only: bool = True,
    simulacra_dir: Path = DEFAULT_SIMULACRA_DIR,
    v2: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rng = random.Random(seed)
    projector = load_projector(simulacra_dir)

    records: List[Dict[str, Any]] = []
    kind_counts: Counter[str] = Counter()
    field_counts: Counter[str] = Counter()
    body_check_counts: Counter[str] = Counter()
    req_lengths: List[int] = []
    dbs_exported = 0
    lives_exported = 0

    for life_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        if completed_only and not (life_dir / "_complete.json").is_file():
            continue
        db_paths = sorted(life_dir.glob("*/runtime.sqlite3"))
        if not db_paths:
            continue
        lives_exported += 1
        think_map = _load_think_map(life_dir) if include_think else {}

        for db_path in db_paths:
            dbs_exported += 1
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
                    if archived is not None:
                        raw_req = zlib.decompress(archived).decode("utf-8")
                    else:
                        raw_req = row["request"]
                    req = json.loads(raw_req)
                    dec = json.loads(row["decision"])
                except (json.JSONDecodeError, zlib.error, UnicodeDecodeError):
                    continue
                if not isinstance(req, dict) or not isinstance(dec, dict):
                    continue

                base_req = req
                if projector is not None and "tick" in req:
                    try:
                        base_req = projector(req)
                    except Exception:  # noqa: BLE001
                        base_req = req

                use_compact = rng.random() < compact_ratio
                user_req = compact_request(base_req) if use_compact else base_req
                if v2:
                    from icarus.decision import (
                        SYSTEM_PROMPT_COMPACT as V2_COMPACT,
                        SYSTEM_PROMPT_FULL as V2_FULL,
                    )
                    from upgrade_dataset_v2 import convert_decision as v2_convert_decision
                    sys_prompt = V2_COMPACT if use_compact else V2_FULL
                    export_dec = v2_convert_decision(dec, Counter())
                else:
                    sys_prompt = SYSTEM_PROMPT_COMPACT if use_compact else SYSTEM_PROMPT_FULL
                    export_dec = dec

                char_id = (
                    dec.get("character_id")
                    or req.get("character_id")
                    or (req.get("identity_anchor") or {}).get("character_id")
                    or db_path.parent.name
                )
                event_id = str(row["id"])
                event_kind = str((req.get("event") or {}).get("kind", "unknown"))

                think = think_map.get((str(char_id), event_id), "")
                assistant_content = json.dumps(export_dec, ensure_ascii=False)
                if think and include_think and not v2:
                    assistant_content = f"[THINK]{think}[/THINK]{assistant_content}"

                user_content = json.dumps(user_req, ensure_ascii=False)
                req_lengths.append(len(user_content))
                kind_counts[event_kind] += 1
                for k in (
                    "presentation",
                    "reply",
                    "experience",
                    "activity",
                    "behavior",
                    "focus",
                    "need_deferral",
                    "remember",
                    "dream",
                    "notebook",
                    "learning",
                    "goal_events",
                    "motivation_events",
                    "plans",
                    "dialect",
                    "appraisal",
                ):
                    if k in export_dec and export_dec[k]:
                        field_counts[k] += 1
                beh = export_dec.get("behavior")
                if isinstance(beh, dict):
                    for bk in ("tool_call", "opportunity", "expectation"):
                        if beh.get(bk):
                            field_counts[f"behavior.{bk}"] += 1
                bc = dec.get("body_check")
                if isinstance(bc, dict):
                    label = (
                        "all_quiet"
                        if (not bc.get("ate") and not bc.get("slept") and bc.get("sensation") == "none")
                        else f"ate={bc.get('ate')}|slept={bc.get('slept')}|sens={bc.get('sensation')}"
                    )
                    body_check_counts[label] += 1

                records.append(
                    {
                        "task": "sim_decide",
                        "source": f"life_gen:{life_dir.name}:{char_id}",
                        "character_id": char_id,
                        "event_id": event_id,
                        "event_kind": event_kind,
                        "compact": use_compact,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_content},
                            {"role": "assistant", "content": assistant_content},
                        ],
                    }
                )

    stats = {
        "lives_exported": lives_exported,
        "dbs_exported": dbs_exported,
        "records": len(records),
        "event_kinds": dict(kind_counts),
        "decision_fields": dict(field_counts),
        "body_check": dict(body_check_counts),
        "avg_user_chars": (sum(req_lengths) // len(req_lengths)) if req_lengths else 0,
        "max_user_chars": max(req_lengths) if req_lengths else 0,
    }
    return records, stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export multi-day synthetic life DBs to SFT JSONL.")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runtime" / "life_runs")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "training_data" / "life_runs.jsonl")
    parser.add_argument("--compact-ratio", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--v2", action="store_true", help="Export using v2 contract (presentation first, no [THINK], drop host-filled IDs).")
    parser.add_argument("--include-incomplete", action="store_true")
    parser.add_argument("--simulacra-dir", type=Path, default=DEFAULT_SIMULACRA_DIR)
    args = parser.parse_args(argv)

    records, stats = export_life_runs(
        args.runs_dir,
        compact_ratio=args.compact_ratio,
        seed=args.seed,
        include_think=(not args.no_think and not args.v2),
        completed_only=not args.include_incomplete,
        simulacra_dir=args.simulacra_dir,
        v2=args.v2,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(json.dumps({"out": str(args.out), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
