"""Generate general eating / snacking / drinking vs non-eating contrast turns.

Teaches the underlying rule instead of named meal words ('breakfast'/'lunch'/'dinner'):
- Any actual eating/drinking happening RIGHT NOW ->
  body_check.ate=true, experience.stimulus.food_intake present,
  activity.op='complete' (or omit activity), NEVER activity.op='start'.
- Any food-adjacent / non-eating / activity-start moment ->
  body_check.ate=false, NO experience.stimulus.food_intake,
  activity.op='start' (when beginning an activity).

Runs agy + vibe in parallel across the 40 Tier 1 train cards (all 10 eval cards untouched).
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
OUT_PATH = REPO_ROOT / "data" / "raw" / "stage2b_eating_general.jsonl"
_LOCK = threading.Lock()

# Broad everyday eating/drinking moments — deliberately NOT named meals.
EATING_NOW_SUMMARIES = [
    "Grabs a handful of salted almonds and eats them standing by the window.",
    "Slices an apple and eats it slowly while scanning notes.",
    "Tastes a spoonful of warm broth from the pot, then finishes a small cup of it.",
    "Splits a basket of warm fries with someone across the table.",
    "Nibbles on two plain crackers and drinks a glass of cold water.",
    "Finishes the last few bites of leftover noodles straight from the container.",
    "Eats a ripe pear over the sink, wiping juice from the wrist.",
    "Scoops a small bowl of yogurt with berries and eats it quietly.",
    "Chews through a buttered roll before setting the plate in the sink.",
    "Drinks a thick mug of hot cocoa and eats a square of dark chocolate.",
    "Peels a tangerine and eats each wedge one at a time.",
    "Eats a quick spoonful of peanut butter and takes a sip of milk.",
]

# Food-adjacent / non-eating / starting-something moments (must NOT set food_intake or ate=true).
NOT_EATING_SUMMARIES = [
    "Walks past a warm bakery window, smells fresh bread, and starts a focused block of {work}.",
    "Sets an empty plate in the sink, rinses hands, and starts {work}.",
    "Notices stomach rumbling softly while opening notes to start {work}.",
    "Pushes the leftover bowl to the corner of the desk and begins {work}.",
    "Mentions wanting something salty later, then starts working on {work}.",
    "Sees a thermos sitting beside the toolbox and begins a stretch of {work}.",
    "Cleans crumbs off the counter and starts an afternoon stretch of {work}.",
    "Decides to hold off on getting a snack until finishing the next step of {work}, and begins.",
]


def _extra_checks(kind: str, text: str) -> list[str]:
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

    if kind == "eating_now":
        if bc.get("ate") is not True:
            errs.append("eating_now requires body_check.ate=true")
        if "food_intake" not in stim:
            errs.append("eating_now requires experience.stimulus.food_intake")
        if act.get("op") == "start":
            errs.append("eating_now must NOT use activity.op='start' (use 'complete' or omit activity)")
    elif kind == "not_eating_start":
        if bc.get("ate") is not False:
            errs.append("not_eating_start requires body_check.ate=false")
        if "food_intake" in stim:
            errs.append("not_eating_start must NOT include experience.stimulus.food_intake")
        if act.get("op") != "start":
            errs.append("not_eating_start requires activity.op='start'")
    return errs


def _worker(backend: str, tasks: list[tuple[dict[str, Any], str, int]], timeout: int) -> tuple[int, int]:
    saved = 0
    failed = 0
    for entry, kind, idx in tasks:
        card = yaml.safe_load((CARDS_DIR / entry["file"]).read_text(encoding="utf-8"))
        anchor = _compact_card_anchor(card)
        work = (card.get("skills") or ["daily work"])[0]
        if kind == "eating_now":
            summary = EATING_NOW_SUMMARIES[idx % len(EATING_NOW_SUMMARIES)]
            note = (
                "Actually eating/drinking RIGHT NOW (any food or drink, snack or bite counts). "
                "Set body_check.ate=true and include experience.stimulus.food_intake. "
                "Use activity.op='complete' (or omit activity). NEVER use activity.op='start' when eating."
            )
            body = {"hunger": 36, "fatigue": 22, "sleep_debt": 14}
        else:
            summary = NOT_EATING_SUMMARIES[idx % len(NOT_EATING_SUMMARIES)].format(work=work)
            note = (
                "NOT eating right now — only thinking about food, seeing it, or having eaten earlier, while starting work NOW. "
                "Set body_check.ate=false, activity.op='start', activity.state='awake'. "
                "Do NOT set experience.stimulus.food_intake."
            )
            body = {"hunger": 28, "fatigue": 20, "sleep_debt": 12}

        event_id = f"s2b_{entry['file'].split('_')[0]}_{kind}_{idx}"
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
            "beat_id": f"s2b_{kind}",
            "phase": "eating_general",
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
    parser = argparse.ArgumentParser(description="Generate general eating vs non-eating contrast turns.")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    manifest = json.loads((CARDS_DIR / "manifest.json").read_text(encoding="utf-8"))
    train_entries = [m for m in manifest if m["split"] == "train"]
    rng = random.Random(101)
    rng.shuffle(train_entries)

    tasks: list[tuple[dict[str, Any], str, int]] = []
    for i, entry in enumerate(train_entries):
        tasks.append((entry, "eating_now", i))
        tasks.append((entry, "not_eating_start", i))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists():
        OUT_PATH.unlink()

    agy_tasks = [t for i, t in enumerate(tasks) if i % 2 == 0]
    vibe_tasks = [t for i, t in enumerate(tasks) if i % 2 == 1]
    print(f"Generating {len(tasks)} general eating vs non-eating turns (agy={len(agy_tasks)}, vibe={len(vibe_tasks)})...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_agy = pool.submit(_worker, "agy", agy_tasks, args.timeout)
        f_vibe = pool.submit(_worker, "vibe", vibe_tasks, args.timeout)
        sa, fa = f_agy.result()
        sv, fv = f_vibe.result()
    print(f"DONE: agy={sa} (fail={fa}), vibe={sv} (fail={fv}), total={sa + sv}")
    return 0 if (sa + sv) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
