"""Validate JSONL training/eval records against Simulacra's live contract.

Each JSONL line may be either:
- ``{"request": {...}, "messages": [{"role": ..., "content": ...}, ...]}``
- ``{"request": {...}, "assistant": "..."}``
General-chat replay records with ``"task": "general_chat"`` are checked only
for forbidden template tokens and non-empty assistant content.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from contract import FORBIDDEN_TOKENS, validate_decision


def validate_file(path: Path, *, require_nonempty_appraisal: bool = False) -> tuple[int, int, list[str]]:
    total = 0
    invalid = 0
    sample_errors: list[str] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            raw = raw.strip()
            if not raw:
                continue
            total += 1
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                invalid += 1
                if len(sample_errors) < 20:
                    sample_errors.append(f"line {line_no}: invalid JSON ({exc.msg})")
                continue

            if not isinstance(row, dict):
                invalid += 1
                if len(sample_errors) < 20:
                    sample_errors.append(f"line {line_no}: row must be an object")
                continue

            assistant_text = row.get("assistant")
            if assistant_text is None and isinstance(row.get("messages"), list):
                for msg in reversed(row["messages"]):
                    if isinstance(msg, dict) and msg.get("role") == "assistant":
                        assistant_text = msg.get("content")
                        break

            if not isinstance(assistant_text, str) or not assistant_text.strip():
                invalid += 1
                if len(sample_errors) < 20:
                    sample_errors.append(f"line {line_no}: missing assistant content")
                continue

            if row.get("task") == "general_chat":
                bad = [tok for tok in FORBIDDEN_TOKENS if tok in assistant_text]
                if bad:
                    invalid += 1
                    if len(sample_errors) < 20:
                        sample_errors.append(f"line {line_no}: forbidden tokens {bad}")
                continue

            request = row.get("request")
            if not isinstance(request, dict):
                invalid += 1
                if len(sample_errors) < 20:
                    sample_errors.append(f"line {line_no}: missing request object")
                continue

            errs = validate_decision(
                request,
                assistant_text,
                require_nonempty_appraisal=require_nonempty_appraisal,
            )
            if errs:
                invalid += 1
                if len(sample_errors) < 20:
                    sample_errors.append(f"line {line_no}: {'; '.join(errs)}")

    return total, invalid, sample_errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Icarus JSONL datasets against Simulacra.")
    parser.add_argument("files", nargs="+", type=Path, help="JSONL files to validate")
    parser.add_argument(
        "--require-nonempty-appraisal",
        action="store_true",
        help="Fail records that emit empty appraisal: {}",
    )
    args = parser.parse_args()

    exit_code = 0
    for file_path in args.files:
        total, invalid, sample_errors = validate_file(
            file_path,
            require_nonempty_appraisal=args.require_nonempty_appraisal,
        )
        print(f"{file_path}: {total - invalid}/{total} valid ({invalid} invalid)")
        for err in sample_errors:
            print(f"  - {err}")
        if invalid:
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
