"""Generate targeted Stage 2 contrast turns (meal vs activity.op='start').

Fixes the exact Stage 1 held-out errors (7/8 failures were food_intake on activity.op='start'):
- ``meal_complete`` beats: eating/drinking actually happens in THIS turn ->
  body_check.ate=true, experience.stimulus.food_intake present, activity.op='complete' (never 'start').
- ``start_no_food`` beats: starting work/activity right after a meal or while coffee/food sits nearby ->
  body_check.ate=false, activity.op='start', NO food_intake anywhere in experience.stimulus.

Runs agy + vibe in parallel strictly across the 40 Tier 1 train cards (all 10 eval cards untouched).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import sys
import threading
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = SCRIPT_DIR.parent
REPO_ROOT = TRAINING_DIR.parent
for p in (TRAINING_DIR, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from contract import split_think_and_json, validate_decision  # noqa: E402
from run_parallel_gen import SYSTEM_PROMPT, _call_cli, _compact_card_anchor, _strip_fences  # noqa: E402

CARDS_DIR = SCRIPT_DIR / "cards"
OUT_PATH = REPO_ROOT / "data" / "raw" / "stage2_contrast.jsonl"
_LOCK = threading.Lock()

MEAL_SUMMARIES = [
    "Pours coffee and eats buttered toast at the kitchen table before starting the day.",
    "Finishes a warm bowl of oatmeal and a mug of tea after waking up.",
    "Sits down for a quick sandwich and cold water during a midday break.",
    "Eats a simple egg and rice breakfast while listening to the morning rain.",
]

START_SUMMARIES = [
    "Sets the empty coffee mug down and begins a focused stretch of {work}.",
    "Wipes crumbs off the workbench, clears the breakfast plate aside, and starts {work}.",
    "Finishes morning chores and opens the {work} notebook to start the main session.",
    "Steps away from the lunch table with full stomach and starts an afternoon block of {work}.",
]


def _extra_checks(beat_kind: str, text: str) -> list[str]:
    errs: list[str] = []
    try:
        _, j = split_think_and_json(text)
        d = json.loads(j)
    except Exception as exc:
        return [f"parse error: {exc}"]

    bc = d.get("body_check") or {}
    exp = d.get("experience") if isinstance(d.get("experience"), dict) else {}
    stim = exp.get("stimulus") if isinstance(exp.get("stimulus"), dict) else {}
    act = d.get("activity") if isinstance(d.get("activity"), dict) else {}

    if beat_kind == "meal_complete":
        if bc.get("ate") is not True:
            errs.append("meal_complete requires body_check.ate=true")
        if "food_intake" not in stim:
            errs.append("meal_complete requires experience.stimulus.food_intake")
        if act.get("op") == "start":
            errs.append("meal_complete must NOT use activity.op='start' (use 'complete' or omit activity)")
    elif beat_kind == "start_no_food":
        if bc.get("ate") is not False:
            errs.append("start_no_food requires body_check.ate=false")
        if "food_intake" in stim:
            errs.append("start_no_food must NOT include experience.stimulus.food_intake")
        if act.get("op") != "start":
            errs.append("start_no_food requires activity.op='start'")
    return errs


def _worker(backend: str, tasks: list[tuple[dict[str, Any], str, int]], timeout: int) -> tuple[int, int]:
    saved = 0
    failed = 0
    for entry, kind, idx in tasks:
        card = yaml.safe_load((CARDS_DIR / entry["file"]).read_text(encoding="utf-8"))
        anchor = _compact_card_anchor(card)
        work = (card.get("skills") or ["daily work"])[0]
        if kind == "meal_complete":
            summary = MEAL_SUMMARIES[idx % len(MEAL_SUMMARIES)]
            note = (
                "Eating a meal RIGHT NOW. Set body_check.ate=true and include experience.stimulus.food_intake. "
                "Use activity.op='complete' (or omit activity). NEVER use activity.op='start' on a meal turn."
            )
            body = {"hunger": 44, "fatigue": 16, "sleep_debt": 12}
        else:
            summary = START_SUMMARIES[idx % len(START_SUMMARIES)].format(work=work)
            note = (
                "Food/coffee already happened EARLIER — starting work NOW. "
                "Set body_check.ate=false, activity.op='start', activity.state='awake'. "
                "Do NOT set experience.stimulus.food_intake."
            )
            body = {"hunger": 10, "fatigue": 14, "sleep_debt": 10}

        event_id = f"s2_{entry['file'].split('_')[0]}_{kind}_{idx}"
        request = {
            "identity_anchor": anchor,
            "event": {"id": event_id, "kind": "world", "summary": summary},
            "body_state": body,
            "recent": [],
            "scene_note": note,
        }
        base_prompt = json.dumps(request, ensure_ascii=False)
        prompt = f"REQUEST:\n{base_prompt}\nInclude at least one non-empty numeric key in appraisal (0..100)."
        accepted: str | None = None
        last_errs: list[str] = []

        for _ in range(3):
            try:
                raw = _call_cli(backend, SYSTEM_PROMPT, prompt, timeout=timeout)
                cand = _strip_fences(raw)
                errs = validate_decision(request, cand, require_nonempty_appraisal=True)
                if not errs:
                    errs = _extra_checks(kind, cand)
                if not errs:
                    accepted = cand
                    break
                last_errs = errs
            except Exception as exc:
                last_errs = [str(exc)]
            prompt = (
                f"REQUEST:\n{base_prompt}\n\n"
                f"PREVIOUS ATTEMPT FAILED: {'; '.join(last_errs)}\n"
                "Return ONLY the raw JSON object (optional leading [THINK]...[/THINK])."
            )

        if accepted is None:
            failed += 1
            with _LOCK:
                print(f"[{backend}] FAIL {event_id}: {last_errs}", flush=True)
            continue

        row = {
            "task": "sim_decide",
            "backend": backend,
            "card_file": entry["file"],
            "realm": entry["realm"],
            "mode": entry["mode"],
            "split": "train",
            "beat_id": f"s2_{kind}",
            "phase": "contrast",
            "kind": "world",
            "request": request,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": base_prompt},
                {"role": "assistant", "content": accepted},
            ],
        }
        with _LOCK:
            with OUT_PATH.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            saved += 1
            print(f"[{backend}] OK   {event_id} (saved={saved})", flush=True)
    return saved, failed


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Stage 2 meal vs activity.op='start' contrast turns.")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    manifest = json.loads((CARDS_DIR / "manifest.json").read_text(encoding="utf-8"))
    train_entries = [m for m in manifest if m["split"] == "train"]
    rng = random.Random(42)
    rng.shuffle(train_entries)

    # 80 total contrast turns: 1 meal_complete + 1 start_no_food per train card.
    tasks: list[tuple[dict[str, Any], str, int]] = []
    for i, entry in enumerate(train_entries):
        tasks.append((entry, "meal_complete", i))
        tasks.append((entry, "start_no_food", i))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists():
        OUT_PATH.unlink()

    agy_tasks = [t for i, t in enumerate(tasks) if i % 2 == 0]
    vibe_tasks = [t for i, t in enumerate(tasks) if i % 2 == 1]
    print(f"Generating {len(tasks)} Stage 2 contrast turns (agy={len(agy_tasks)}, vibe={len(vibe_tasks)})...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_agy = pool.submit(_worker, "agy", agy_tasks, args.timeout)
        f_vibe = pool.submit(_worker, "vibe", vibe_tasks, args.timeout)
        sa, fa = f_agy.result()
        sv, fv = f_vibe.result()
    print(f"DONE: agy={sa} (fail={fa}), vibe={sv} (fail={fv}), total={sa + sv}")
    return 0 if (sa + sv) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
