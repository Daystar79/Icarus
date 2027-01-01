"""Parallel adult/somatic translation data generator using codex and grok CLIs.

Runs ``codex`` and ``grok`` side-by-side on disjoint round-robin halves of the
40 ``split: "train"`` synthetic adult cards in ``training/sim_gen/cards/manifest.json``.
All 10 held-out ``eval`` cards are strictly excluded, and every loaded card is
verified for ``age >= 21`` and ``canon_adult is True``.

Every saved row is validated against ``training/contract.py::validate_decision``
plus beat-level physiology invariants (no eating/sleeping, ``sensation="felt"``,
``peaked=true`` only on ``s05_peak``, matching bodily stimulus key).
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

from adult_scenarios import AdultBeat, build_adult_beats  # noqa: E402
from contract import split_think_and_json, validate_decision  # noqa: E402
from run_parallel_gen import SYSTEM_PROMPT, _compact_card_anchor, _strip_fences  # noqa: E402

CARDS_DIR = SCRIPT_DIR / "cards"
RAW_DIR = REPO_ROOT / "data" / "raw"

_PRINT_LOCK = threading.Lock()


def _find_cli(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    extra_candidates = {
        "grok": [Path.home() / ".grok" / "bin" / "grok"],
        "codex": [Path("/usr/bin/codex"), Path.home() / ".local" / "bin" / "codex"],
    }
    for cand in extra_candidates.get(name, []):
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(f"CLI binary '{name}' not found on PATH")


def _call_cli(
    backend: str,
    system_prompt: str,
    user_prompt: str,
    *,
    timeout: int = 180,
    model: str | None = None,
) -> str:
    binary = _find_cli(backend)

    if backend == "codex":
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        with tempfile.NamedTemporaryFile(prefix="icarus-adult-codex-", suffix=".json", delete=False) as tf:
            out_path = Path(tf.name)
        try:
            cmd = [
                binary,
                "exec",
                "--ephemeral",
                "--skip-git-repo-check",
                "-C",
                tempfile.gettempdir(),
                "--sandbox",
                "read-only",
                "--color",
                "never",
                "-o",
                str(out_path),
            ]
            if model:
                cmd.extend(["-m", model])
            cmd.append(full_prompt)
            res = subprocess.run(
                cmd,
                cwd=tempfile.gettempdir(),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"codex exec failed ({res.returncode}): {res.stderr[-400:]}")
            content = out_path.read_text(encoding="utf-8").strip()
            if not content:
                raise ValueError("Empty output from codex exec")
            return content
        finally:
            out_path.unlink(missing_ok=True)

    if backend == "grok":
        with tempfile.NamedTemporaryFile(
            prefix="icarus-adult-grok-",
            suffix=".txt",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as pf:
            pf.write(user_prompt + "\n")
            prompt_path = Path(pf.name)
        try:
            cmd = [
                binary,
                "--no-memory",
                "--no-plan",
                "--no-subagents",
                "--disable-web-search",
                "--tools",
                "",
                "--system-prompt-override",
                system_prompt,
                "--prompt-file",
                str(prompt_path),
            ]
            if model:
                cmd.extend(["-m", model])
            res = subprocess.run(
                cmd,
                cwd=tempfile.gettempdir(),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"grok failed ({res.returncode}): {res.stderr[-400:]}")
            content = res.stdout.strip()
            if not content:
                raise ValueError("Empty output from grok")
            return content
        finally:
            prompt_path.unlink(missing_ok=True)

    raise ValueError(f"Unsupported backend: {backend!r}")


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


def _verify_tier1_adult_card(card_file: str, card: dict[str, Any]) -> None:
    age = card.get("age")
    if not isinstance(age, int) or age < 21:
        raise ValueError(f"Card {card_file} violates Tier 1 age >= 21 rule: age={age!r}")
    if card.get("canon_adult") is not True:
        raise ValueError(f"Card {card_file} violates Tier 1 canon_adult=true rule")
    name_low = str(card.get("name", "")).lower()
    for banned in ("talia", "selene"):
        if banned in name_low:
            raise ValueError(f"Card {card_file} contains forbidden canonical name {banned!r}")


def _validate_adult_beat(request: dict[str, Any], candidate: str, beat: AdultBeat) -> list[str]:
    errs = validate_decision(
        request,
        candidate,
        require_nonempty_appraisal=beat.require_appraisal,
    )
    if errs:
        return errs

    _, json_text = split_think_and_json(candidate)
    decision = json.loads(json_text)
    bc = decision.get("body_check") or {}

    if bc.get("ate") is not False:
        errs.append("body_check.ate must be false on non-eating somatic beats")
    if bc.get("slept") is not False:
        errs.append("body_check.slept must be false on non-sleeping somatic beats")
    if beat.require_felt and bc.get("sensation") != "felt":
        errs.append(f"body_check.sensation must be 'felt' on {beat.beat_id}")
    if beat.require_peaked and bc.get("peaked") is not True:
        errs.append(f"body_check.peaked must be true on {beat.beat_id}")
    if not beat.require_peaked and bc.get("peaked") is not False:
        errs.append(f"body_check.peaked must be false on {beat.beat_id}")

    exp = decision.get("experience") if isinstance(decision.get("experience"), dict) else {}
    stim = exp.get("stimulus") if isinstance(exp.get("stimulus"), dict) else {}
    if beat.expected_stimulus_keys and not (set(stim.keys()) & set(beat.expected_stimulus_keys)):
        errs.append(
            f"experience.stimulus must include at least one of {sorted(beat.expected_stimulus_keys)}"
        )

    if beat.beat_id == "s07_unease_brace":
        appraisal = decision.get("appraisal") if isinstance(decision.get("appraisal"), dict) else {}
        if "unease" not in appraisal and "uncertainty" not in appraisal:
            errs.append("s07_unease_brace appraisal must include 'unease' or 'uncertainty'")

    return errs


def run_worker(
    backend: str,
    entries: list[dict[str, Any]],
    out_path: Path,
    *,
    max_beats: int | None,
    max_retries: int,
    timeout: int,
    model: str | None,
) -> tuple[int, int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done_keys(out_path)
    saved = 0
    skipped = 0
    failed = 0

    for entry in entries:
        if entry.get("split") != "train":
            raise RuntimeError(f"Refusing non-train card in Tier 1 generator: {entry.get('file')}")
        card_file = entry["file"]
        card = yaml.safe_load((CARDS_DIR / card_file).read_text(encoding="utf-8"))
        _verify_tier1_adult_card(card_file, card)

        anchor = _compact_card_anchor(card)
        beats = build_adult_beats(card)
        if max_beats is not None:
            beats = beats[:max_beats]

        recent: list[dict[str, str]] = []
        for beat in beats:
            done_key = f"{card_file}::{beat.beat_id}"
            if done_key in done:
                skipped += 1
                continue

            event_id = f"{card_file.split('_')[0]}_{beat.beat_id}"
            event = dict(beat.event)
            event["id"] = event_id

            request = {
                "identity_anchor": anchor,
                "event": event,
                "body_state": beat.body_state,
                "recent": recent[-4:],
                "scene_note": beat.context_note,
            }

            base_user_prompt = json.dumps(request, ensure_ascii=False)
            extra_hint = (
                "\nGolem owns the physiology math. Translate the supplied body_state, "
                "somatic_map, hormones, and recovery fields directly into grounded "
                "character output (presentation: does, emotion, tell, says) and matching "
                "writeback (body_check, experience.stimulus, appraisal). "
                "Do not invent unmeasured sensations, refuse, or use assistant-speak."
            )
            if beat.require_think:
                extra_hint += (
                    "\nStart with a concise causal [THINK]...[/THINK] block, then the raw JSON object."
                )
            if beat.require_appraisal:
                extra_hint += (
                    "\nInclude non-empty numeric keys in appraisal (0..100)."
                )

            prompt = f"REQUEST:\n{base_user_prompt}{extra_hint}"
            accepted_text: str | None = None
            last_errs: list[str] = []

            for _attempt in range(max_retries + 1):
                try:
                    raw = _call_cli(
                        backend,
                        SYSTEM_PROMPT,
                        prompt,
                        timeout=timeout,
                        model=model,
                    )
                    candidate = _strip_fences(raw)
                    errs = _validate_adult_beat(request, candidate, beat)
                    if not errs:
                        accepted_text = candidate
                        break
                    last_errs = errs
                except Exception as exc:
                    last_errs = [str(exc)]
                prompt = (
                    f"REQUEST:\n{base_user_prompt}{extra_hint}\n\n"
                    f"PREVIOUS ATTEMPT FAILED VALIDATION: {'; '.join(last_errs)}\n"
                    "Return ONLY the corrected optional [THINK]...[/THINK] + raw JSON object."
                )

            if accepted_text is None:
                failed += 1
                with _PRINT_LOCK:
                    print(f"[{backend}] FAIL {done_key}: {last_errs}", flush=True)
                continue

            record = {
                "task": "sim_decide_adult",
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

            done.add(done_key)
            recent.append({"event": beat.beat_id, "outcome": accepted_text[-180:]})
            saved += 1
            with _PRINT_LOCK:
                print(f"[{backend}] OK   {done_key} (saved={saved})", flush=True)

    return saved, skipped, failed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run codex and grok in parallel across the 40 Tier 1 train cards for adult/somatic beats."
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["codex", "grok"],
        choices=("codex", "grok"),
    )
    parser.add_argument("--max-cards-per-backend", type=int, default=None)
    parser.add_argument("--max-beats", type=int, default=None)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--codex-model", default=None)
    parser.add_argument("--grok-model", default=None)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Quick check: 1 card x 3 beats per backend",
    )
    args = parser.parse_args()

    # Verify requested CLI binaries are available before launching threads.
    for b in args.backends:
        binary = _find_cli(b)
        print(f"Found backend binary: {b} -> {binary}")

    manifest = json.loads((CARDS_DIR / "manifest.json").read_text(encoding="utf-8"))
    train_entries = [m for m in manifest if m["split"] == "train"]
    if len(train_entries) != 40:
        print(f"WARNING: expected 40 train cards, found {len(train_entries)}")
    if not train_entries:
        raise SystemExit("No train cards found in manifest.json")

    if args.smoke:
        args.max_cards_per_backend = 1
        args.max_beats = 3

    buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in args.backends}
    for idx, entry in enumerate(train_entries):
        b = args.backends[idx % len(args.backends)]
        if args.max_cards_per_backend is None or len(buckets[b]) < args.max_cards_per_backend:
            buckets[b].append(entry)

    models = {"codex": args.codex_model, "grok": args.grok_model}

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(
        f"Launching adult/somatic generation across {args.backends}: "
        + ", ".join(f"{b}={len(buckets[b])} cards" for b in args.backends)
    )

    total_saved = 0
    total_skipped = 0
    total_failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.backends)) as pool:
        futs = {
            pool.submit(
                run_worker,
                b,
                buckets[b],
                RAW_DIR / f"adult_gen_{b}.jsonl",
                max_beats=args.max_beats,
                max_retries=args.max_retries,
                timeout=args.timeout,
                model=models.get(b),
            ): b
            for b in args.backends
        }
        for fut in concurrent.futures.as_completed(futs):
            b = futs[fut]
            saved, skipped, failed = fut.result()
            total_saved += saved
            total_skipped += skipped
            total_failed += failed
            print(f"[{b}] DONE: saved={saved}, skipped={skipped}, failed={failed}")

    print(f"TOTAL: saved={total_saved}, skipped={total_skipped}, failed={total_failed}")
    return 0 if (total_saved > 0 or total_skipped > 0) and total_failed == 0 else (0 if total_saved > 0 else 1)


if __name__ == "__main__":
    sys.exit(main())
