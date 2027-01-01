"""Build data/processed/train.jsonl and val.jsonl from validated raw day-gen files.

Splits cleanly by character card (zero card leakage between train and val) and
validates every single row through ``training/contract.py``.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from contract import validate_decision  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build train/val JSONL splits from raw day-gen files.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        default=None,
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument(
        "--include-adult",
        action="store_true",
        help="Also include data/raw/adult_gen_*.jsonl (only used when --inputs is not given)",
    )
    parser.add_argument("--val-cards", type=int, default=4, help="Number of train cards held out for epoch val loss")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.inputs is None:
        raw_dir = REPO_ROOT / "data" / "raw"
        args.inputs = [raw_dir / "day_gen_agy.jsonl", raw_dir / "day_gen_vibe.jsonl"]
        if args.include_adult:
            args.inputs += sorted(raw_dir.glob("adult_gen_*.jsonl"))

    rows: list[dict] = []
    skipped = 0
    for path in args.inputs:
        with path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                raw = raw.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                errs = validate_decision(row["request"], row["messages"][-1]["content"])
                if errs:
                    skipped += 1
                    continue
                rows.append(row)

    cards = sorted({r["card_file"] for r in rows})
    rng = random.Random(args.seed)
    val_card_set = set(rng.sample(cards, k=min(args.val_cards, max(1, len(cards) // 5))))

    train_rows = [r for r in rows if r["card_file"] not in val_card_set]
    val_rows = [r for r in rows if r["card_file"] in val_card_set]
    rng.shuffle(train_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        out_path = args.out_dir / name
        with out_path.open("w", encoding="utf-8") as handle:
            for r in subset:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Prepared {len(train_rows)} train / {len(val_rows)} val rows (skipped={skipped}, val_cards={len(val_card_set)})")
    print(f"  train backends: {dict(Counter(r['backend'] for r in train_rows))}")
    print(f"  train modes:    {dict(Counter(r['mode'] for r in train_rows))}")
    print(f"  train kinds:    {dict(Counter(r['kind'] for r in train_rows))}")
    print(f"  val cards:      {sorted(val_card_set)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
