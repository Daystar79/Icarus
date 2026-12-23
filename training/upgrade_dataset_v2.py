#!/usr/bin/env python3
"""Convert legacy Icarus training JSONL rows to the current Simulacra/Icarus v2 contract.

Does NOT modify any existing training or validation files. Reads legacy
`life_runs_combined.jsonl` (or any compatible JSONL) and writes a clean v2
dataset under `--out-dir` (default: `data/processed_v2/`).

Conversions (honest, zero invented content):
- Strips leading `[THINK]...[/THINK]` / `<think>...</think>` for live-turn targets.
- Converts legacy top-level `reply` -> `presentation` (`does` + `says`):
    * Leading `*beat*` spans lift to `presentation.does` (only if `does` is empty).
    * Remaining spoken text stays in `presentation.says` with paragraphs intact.
    * Never invents `emotion` or `tell` text from legacy `reply` or `feels`.
- Drops literal placeholder strings (`"none"`, `"n/a"`, `"null"`) in optional beats.
- Places `presentation` first when present (matching `Incoming` GBNF order).
- Drops host-filled `id` and `character_id` from assistant decision targets.
- Refreshes the system prompt to current `icarus.decision.SYSTEM_PROMPT_COMPACT`.
- Writes a deterministic 95/5 train/val split plus `report.json` coverage summary.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ICARUS_ROOT = Path(__file__).resolve().parents[1]
if str(ICARUS_ROOT) not in sys.path:
    sys.path.insert(0, str(ICARUS_ROOT))

from icarus.decision import SYSTEM_PROMPT_COMPACT, split_think_and_body

LEADING_BEAT_RE = re.compile(r"^\s*\*([^*\n]+)\*\s*")
INLINE_BEAT_RE = re.compile(r"\*([^*\n]+)\*")
PLACEHOLDERS = {"none", "n/a", "null"}


def _is_placeholder(val: str) -> bool:
    return not val.strip() or val.strip().lower() in PLACEHOLDERS


def _convert_reply_to_presentation(reply: str) -> Dict[str, str]:
    rest = reply.replace("\r\n", "\n").replace("\r", "\n")
    lifted: List[str] = []
    while True:
        m = LEADING_BEAT_RE.match(rest)
        if not m:
            break
        inner = m.group(1).strip()
        if inner and not _is_placeholder(inner):
            lifted.append(inner)
        rest = rest[m.end() :]
    if "*" in rest:
        rest = INLINE_BEAT_RE.sub(r"\1", rest).replace("*", "")
    says = re.sub(r"\n{3,}", "\n\n", "\n".join(line.rstrip() for line in rest.split("\n"))).strip()

    pres: Dict[str, str] = {}
    if lifted:
        pres["does"] = " ".join(lifted)
    if says and not _is_placeholder(says):
        pres["says"] = says
    return pres


def convert_decision(obj: Dict[str, Any], stats: Counter) -> Dict[str, Any]:
    out = dict(obj)

    # Host fills these on every turn.
    for host_key in ("id", "character_id"):
        if host_key in out:
            out.pop(host_key)
            stats[f"dropped_{host_key}"] += 1

    # Convert legacy reply -> presentation (never inventing emotion or tell).
    if "reply" in out:
        legacy_reply = out.pop("reply")
        if "presentation" not in out and isinstance(legacy_reply, str) and legacy_reply.strip():
            pres = _convert_reply_to_presentation(legacy_reply)
            if pres:
                out["presentation"] = pres
                stats["converted_reply_to_presentation"] += 1
        elif "presentation" in out:
            stats["dropped_duplicate_reply"] += 1

    # Normalize existing presentation if present.
    pres = out.get("presentation")
    if isinstance(pres, dict):
        clean_pres: Dict[str, Any] = {}
        if "feels" in pres:
            feels_val = pres.pop("feels")
            if isinstance(feels_val, str) and not _is_placeholder(feels_val) and not pres.get("emotion"):
                pres["emotion"] = feels_val
                stats["converted_feels_to_emotion"] += 1
        for k in ("does", "emotion", "tell"):
            v = pres.get(k)
            if isinstance(v, str):
                cleaned = " ".join(v.replace("*", "").split())
                if not _is_placeholder(cleaned):
                    clean_pres[k] = cleaned
                else:
                    stats[f"dropped_placeholder_{k}"] += 1
        says = pres.get("says")
        if isinstance(says, str):
            norm = re.sub(r"\n{3,}", "\n\n", says.replace("\r\n", "\n").replace("\r", "\n")).strip()
            if not _is_placeholder(norm):
                clean_pres["says"] = norm
        if clean_pres:
            out["presentation"] = clean_pres
        else:
            out.pop("presentation", None)

    # Reorder so `presentation` appears first when present (matches Incoming GBNF).
    if "presentation" in out:
        ordered: Dict[str, Any] = {"presentation": out["presentation"]}
        for k, v in out.items():
            if k != "presentation":
                ordered[k] = v
        out = ordered
        stats["presentation_first"] += 1

    return out


def convert_row(row: Dict[str, Any], stats: Counter) -> Optional[Dict[str, Any]]:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs:
        stats["skipped_no_messages"] += 1
        return None

    new_msgs: List[Dict[str, str]] = []
    converted_ok = False
    for m in msgs:
        role = m.get("role", "")
        content = m.get("content", "")
        if role == "system":
            new_msgs.append({"role": "system", "content": SYSTEM_PROMPT_COMPACT})
        elif role == "assistant":
            think, body, _issues = split_think_and_body(content)
            if think is not None:
                stats["stripped_think_prefix"] += 1
            try:
                obj = json.loads(body)
            except Exception:
                stats["skipped_bad_json"] += 1
                return None
            if not isinstance(obj, dict):
                stats["skipped_non_object"] += 1
                return None
            v2_obj = convert_decision(obj, stats)
            new_msgs.append({"role": "assistant", "content": json.dumps(v2_obj, ensure_ascii=False)})
            converted_ok = True
        else:
            new_msgs.append({"role": role, "content": content})

    if not converted_ok:
        stats["skipped_no_assistant"] += 1
        return None
    stats["kept"] += 1
    return {"messages": new_msgs}


def main() -> int:
    parser = argparse.ArgumentParser(description="Upgrade legacy Icarus training JSONL to v2 contract.")
    parser.add_argument(
        "--input",
        type=Path,
        default=ICARUS_ROOT / "training_data" / "life_runs_combined.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ICARUS_ROOT / "data" / "processed_v2",
    )
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Compute stats only; write no files.")
    args = parser.parse_args()

    stats: Counter = Counter()
    key_counts: Counter = Counter()
    pres_counts: Counter = Counter()
    rows_out: List[Dict[str, Any]] = []

    with args.input.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            stats["input_rows"] += 1
            row = json.loads(line)
            converted = convert_row(row, stats)
            if converted is None:
                continue
            rows_out.append(converted)
            for m in converted["messages"]:
                if m["role"] == "assistant":
                    obj = json.loads(m["content"])
                    for k in obj.keys():
                        key_counts[k] += 1
                    pres = obj.get("presentation")
                    if isinstance(pres, dict):
                        for pk in pres.keys():
                            pres_counts[pk] += 1

    rng = random.Random(args.seed)
    rng.shuffle(rows_out)
    val_n = max(1, int(round(len(rows_out) * args.val_ratio))) if len(rows_out) > 1 else 0
    val_rows = rows_out[:val_n]
    train_rows = rows_out[val_n:]

    report = {
        "input": str(args.input),
        "out_dir": str(args.out_dir),
        "dry_run": args.dry_run,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "stats": dict(sorted(stats.items())),
        "top_level_keys": dict(key_counts.most_common()),
        "presentation_keys": dict(pres_counts.most_common()),
    }

    if not args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name, data in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
            with (args.out_dir / name).open("w", encoding="utf-8") as fh:
                for item in data:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        with (args.out_dir / "report.json").open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
