"""Parallel teacher data generator using agy and vibe side-by-side.

Instead of two CLIs chatting back and forth (wasting 50% of calls on partner turns),
both CLIs run IN PARALLEL on disjoint halves of the 40 Tier 1 train cards, driven by
the deterministic Simulacra day-scenario bank in ``scenarios.py``.

All 10 held-out ``eval`` cards in ``manifest.json`` are strictly excluded.
Every generated row is validated live against ``training/contract.py`` before saving.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = SCRIPT_DIR.parent
REPO_ROOT = TRAINING_DIR.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from contract import validate_decision  # noqa: E402
from scenarios import Beat, build_day_beats  # noqa: E402

CARDS_DIR = SCRIPT_DIR / "cards"
RAW_DIR = REPO_ROOT / "data" / "raw"

SYSTEM_PROMPT = (
    "You are the cognitive decision engine for a Simulacra character.\n"
    "Respond ONLY with an optional leading [THINK]...[/THINK] block followed by a single valid JSON object.\n"
    "No markdown fences, no commentary outside [THINK]...[/THINK] and the JSON object.\n"
    "Strict contract:\n"
    '- "id" must exactly match request.event.id.\n'
    '- "body_check" is REQUIRED with all 4 keys: {"ate": bool, "slept": bool, "sensation": "none"|"felt", "peaked": bool}.\n'
    '  - Set ate=true / slept=true ONLY if eating or sleeping actually happens in THIS event (not earlier turns).\n'
    '  - If sensation="felt", include a matching bodily field in experience.stimulus (e.g. musculoskeletal_soreness, headache, ocular_fatigue, noise_exposure, cold_exposure, social_comfort, etc.).\n'
    '  - If ate=false, do NOT set experience.stimulus.food_intake.\n'
    '- "presentation" uses split keys: "does", "emotion", "tell", "says". NEVER use legacy "feels".\n'
    '- On behavior_timer turns: FORBIDDEN to emit presentation.says or reply.\n'
    '- "appraisal" uses numbers 0..100 for any of: interest, attraction, disgust, unease, uncertainty.\n'
    '- "activity.op" in start|complete|extend|interrupt|resume; "activity.state" in awake|resting|sleeping.\n'
    '  - NEVER set experience.stimulus.food_intake when activity.op="start".\n'
    "- Stay grounded in the character's voice, Realm tendency, and body state. Never use assistant-speak."
)

_PRINT_LOCK = threading.Lock()


def _find_cli(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for cand in (Path("/usr/bin") / name, Path.home() / ".local" / "bin" / name):
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(f"CLI binary '{name}' not found")


def _call_cli(backend: str, system_prompt: str, user_prompt: str, timeout: int = 120, model: str | None = None) -> str:
    binary = _find_cli(backend)
    if backend == "agy":
        cmd = [
            binary,
            "--output-format", "text",
            "--disable-slash-commands",
            "--effort", "low",
            "--sandbox",
        ]
        if model:
            cmd.extend(["--model", model])
        cmd.extend(["--print", f"{system_prompt}\n\n{user_prompt}"])
        res = subprocess.run(cmd, cwd=tempfile.gettempdir(), capture_output=True, text=True, timeout=timeout, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"agy failed ({res.returncode}): {res.stderr[-300:]}")
        return res.stdout.strip()

    if backend == "vibe":
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as sf:
            sf.write(system_prompt + "\n")
            sys_path = Path(sf.name)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as pf:
            pf.write(user_prompt + "\n")
            prompt_path = Path(pf.name)
        try:
            cmd = [
                binary,
                "--workdir", tempfile.gettempdir(),
                "--system-prompt-file", str(sys_path),
                "--prompt-file", str(prompt_path),
                "--output", "text",
                "--enabled-tools", "__none__",
                "--max-turns", "4",
            ]
            if model:
                cmd.extend(["--model", model])
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"vibe failed ({res.returncode}): {res.stderr[-300:]}")
            return res.stdout.strip()
        finally:
            sys_path.unlink(missing_ok=True)
            prompt_path.unlink(missing_ok=True)

    raise ValueError(f"Unsupported backend: {backend!r}")


def _compact_card_anchor(card: dict[str, Any]) -> dict[str, Any]:
    voice = card.get("voice") or {}
    return {
        "name": card["name"],
        "age": card["age"],
        "active_focus": card["active_focus"],
        "latent_anchors": card["latent_anchors"],
        "cognitive_bias": card["cognitive_bias"],
        "cognitive_gift": card["cognitive_gift"],
        "default_somatic_alignment": card["default_somatic_alignment"],
        "voice": {
            "baseline": voice.get("baseline"),
            "register": voice.get("register"),
            "syntactical_engine": voice.get("syntactical_engine"),
            "conversational_stance": voice.get("conversational_stance"),
            "verbal_defense": voice.get("verbal_defense"),
            "generative_stance": voice.get("generative_stance"),
        },
        "skills": card.get("skills", []),
        "goals": card.get("goals", {}),
    }


def _strip_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _load_done_keys(out_path: Path) -> set[str]:
    done: set[str] = set()
    if not out_path.is_file():
        return done
    with out_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                key = f"{obj.get('card_file')}::{obj.get('beat_id')}"
                done.add(key)
            except json.JSONDecodeError:
                continue
    return done


def run_worker(
    backend: str,
    entries: list[dict[str, Any]],
    out_path: Path,
    *,
    max_beats: int | None,
    max_retries: int,
    timeout: int,
    model: str | None,
) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done_keys(out_path)
    saved = 0
    failed = 0

    for entry in entries:
        card_file = entry["file"]
        card = yaml.safe_load((CARDS_DIR / card_file).read_text(encoding="utf-8"))
        anchor = _compact_card_anchor(card)
        beats = build_day_beats(card)
        if max_beats is not None:
            beats = beats[:max_beats]

        recent: list[dict[str, str]] = []
        for beat in beats:
            done_key = f"{card_file}::{beat.beat_id}"
            if done_key in done:
                continue

            event_id = f"{card_file.split('_')[0]}_{beat.beat_id}"
            event = dict(beat.event)
            event["id"] = event_id

            request = {
                "identity_anchor": anchor,
                "event": event,
                "body_state": beat.body_hint,
                "recent": recent[-4:],
                "scene_note": beat.context_note,
            }

            base_user_prompt = json.dumps(request, ensure_ascii=False)
            extra_hint = ""
            if beat.require_think:
                extra_hint += "\nStart with a concise causal [THINK]...[/THINK] block explaining your choice, then the JSON object."
            if beat.require_appraisal:
                extra_hint += "\nInclude at least one non-empty numeric key in appraisal (0..100)."

            prompt = f"REQUEST:\n{base_user_prompt}{extra_hint}"
            accepted_text: str | None = None
            last_errs: list[str] = []

            for attempt in range(max_retries + 1):
                try:
                    raw = _call_cli(backend, SYSTEM_PROMPT, prompt, timeout=timeout, model=model)
                    candidate = _strip_fences(raw)
                    errs = validate_decision(
                        request,
                        candidate,
                        require_nonempty_appraisal=beat.require_appraisal,
                    )
                    if not errs:
                        accepted_text = candidate
                        break
                    last_errs = errs
                except Exception as exc:
                    last_errs = [str(exc)]
                prompt = (
                    f"REQUEST:\n{base_user_prompt}{extra_hint}\n\n"
                    f"PREVIOUS ATTEMPT FAILED VALIDATION: {'; '.join(last_errs)}\n"
                    "Return ONLY the corrected [THINK]...[/THINK] (optional) + raw JSON object."
                )

            if accepted_text is None:
                failed += 1
                with _PRINT_LOCK:
                    print(f"[{backend}] FAIL {done_key}: {last_errs}", flush=True)
                continue

            record = {
                "task": "sim_decide",
                "backend": backend,
                "card_file": card_file,
                "realm": entry["realm"],
                "mode": entry["mode"],
                "split": entry["split"],
                "beat_id": beat.beat_id,
                "phase": beat.phase,
                "kind": beat.kind,
                "request": request,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": base_user_prompt},
                    {"role": "assistant", "content": accepted_text},
                ],
            }
            with out_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

            recent.append({"event": beat.beat_id, "outcome": accepted_text[-180:]})
            saved += 1
            with _PRINT_LOCK:
                print(f"[{backend}] OK   {done_key} (saved={saved})", flush=True)

    return saved, failed


def main() -> int:
    parser = argparse.ArgumentParser(description="Run agy and vibe in parallel across the 40 train cards.")
    parser.add_argument("--backends", nargs="+", default=["agy", "vibe"], choices=("agy", "vibe"))
    parser.add_argument("--max-cards-per-backend", type=int, default=None)
    parser.add_argument("--max-beats", type=int, default=None)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--smoke", action="store_true", help="Quick check: 1 card x 3 beats per backend")
    args = parser.parse_args()

    manifest = json.loads((CARDS_DIR / "manifest.json").read_text(encoding="utf-8"))
    train_entries = [m for m in manifest if m["split"] == "train"]
    if not train_entries:
        raise SystemExit("No train cards found in manifest.json")

    if args.smoke:
        args.max_cards_per_backend = 1
        args.max_beats = 3

    # Partition train cards round-robin across backends so every backend sees every Realm & mode.
    buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in args.backends}
    for idx, entry in enumerate(train_entries):
        b = args.backends[idx % len(args.backends)]
        if args.max_cards_per_backend is None or len(buckets[b]) < args.max_cards_per_backend:
            buckets[b].append(entry)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Launching parallel generation across {args.backends}: " + ", ".join(f"{b}={len(buckets[b])} cards" for b in args.backends))

    total_saved = 0
    total_failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.backends)) as pool:
        futs = {
            pool.submit(
                run_worker,
                b,
                buckets[b],
                RAW_DIR / f"day_gen_{b}.jsonl",
                max_beats=args.max_beats,
                max_retries=args.max_retries,
                timeout=args.timeout,
                model=None,
            ): b
            for b in args.backends
        }
        for fut in concurrent.futures.as_completed(futs):
            b = futs[fut]
            saved, failed = fut.result()
            total_saved += saved
            total_failed += failed
            print(f"[{b}] DONE: saved={saved}, failed={failed}")

    print(f"TOTAL: saved={total_saved}, failed={total_failed}")
    return 0 if total_saved > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
