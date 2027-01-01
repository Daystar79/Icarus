"""Engine-in-the-loop adult/somatic data generator using codex and grok CLIs.

Drives the real Simulacra Rust engine (``simulacra-cli``) one turn at a time
across the 40 ``split: "train"`` synthetic adult cards in
``training/sim_gen/cards/manifest.json``. All 10 held-out ``eval`` cards are
strictly excluded, and every loaded card and partner is verified for
``age >= 21`` and ``canon_adult is True``.

Per-turn loop:
1. Partner turn policy produces an incoming adult event with grounded stimuli.
2. The real Rust engine resolves stimuli, appraisal, arousal/pleasure accumulation,
   orgasm threshold, and recovery/refractory state (body resolves before reply).
3. The teacher writes the character's decision from the **resolved** packet.
4. The decision is validated against ``training/contract.py`` AND the engine's
   actual state (``body_check`` must match engine; reject & regenerate on mismatch,
   never patch).
5. The decision is applied to the real engine via ``resolve``, advancing state
   for the next turn.

Output: ``data/raw/adult_gen_<backend>.jsonl``, rows labelled ``task: "sim_decide"``.
Include them in training with ``training/prepare_dataset.py --include-adult``.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = SCRIPT_DIR.parent
REPO_ROOT = TRAINING_DIR.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from adult_scenarios import (  # noqa: E402
    AdultSceneSeed,
    PartnerTurn,
    build_scene_note,
    build_scene_seed,
    next_partner_turn,
)
from contract import split_think_and_json, validate_decision  # noqa: E402
from engine_driver import EngineError, PreparedTurn, RustEngineSession  # noqa: E402
from run_parallel_gen import SYSTEM_PROMPT, _compact_card_anchor, _strip_fences  # noqa: E402

CARDS_DIR = SCRIPT_DIR / "cards"
RAW_DIR = REPO_ROOT / "data" / "raw"
TASK_LABEL = "sim_decide"
GENERATOR_VERSION = "adult_v3_engine"

_PRINT_LOCK = threading.Lock()

TeacherFn = Callable[[str, str, dict[str, Any]], str]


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


# ---------------------------------------------------------------- resume

def _row_key(obj: dict[str, Any]) -> str:
    return f"{obj.get('card_file')}::{obj.get('beat_id')}"


def _load_saved_rows(out_path: Path, *, repair: bool = True) -> dict[str, dict[str, Any]]:
    """Return saved rows of this generator version keyed by card_file::beat_id.

    A truncated final line (crash mid-write) is removed from the file so the
    next append starts on a fresh line. Rows from older generator versions are
    ignored for resume purposes.
    """
    rows: dict[str, dict[str, Any]] = {}
    if not out_path.is_file():
        return rows
    data = out_path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        tail = data[cut:]
        try:
            json.loads(tail.decode("utf-8"))
            if repair:
                with out_path.open("ab") as handle:
                    handle.write(b"\n")
        except (json.JSONDecodeError, UnicodeDecodeError):
            if repair:
                with out_path.open("r+b") as handle:
                    handle.truncate(cut)
                print(f"Removed truncated final line from {out_path.name}", flush=True)
            data = data[:cut]
        else:
            data = data + b"\n"
    for raw in data.decode("utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or obj.get("generator_version") != GENERATOR_VERSION:
            continue
        rows[_row_key(obj)] = obj
    return rows


def _recent_entry(beat_id: str, row: dict[str, Any] | None) -> dict[str, str]:
    """Recent-history entry for a turn. Failed turns are recorded as failed."""
    if row is None:
        return {"event": beat_id, "status": "failed"}
    content = row["messages"][-1]["content"]
    return {"event": beat_id, "outcome": content[-180:]}


# ---------------------------------------------------------------- cards

def _verify_tier1_adult_card(card_file: str, card: dict[str, Any]) -> None:
    age = card.get("age")
    if not isinstance(age, int) or isinstance(age, bool) or age < 21:
        raise ValueError(f"Card {card_file} violates Tier 1 age >= 21 rule: age={age!r}")
    if card.get("canon_adult") is not True:
        raise ValueError(f"Card {card_file} violates Tier 1 canon_adult=true rule")
    name_low = str(card.get("name", "")).lower()
    for banned in ("talia", "selene"):
        if banned in name_low:
            raise ValueError(f"Card {card_file} contains forbidden canonical name {banned!r}")


def _adult_card_anchor(card: dict[str, Any]) -> dict[str, Any]:
    anchor = _compact_card_anchor(card)
    anchor["biological_sex"] = card.get("biological_sex")
    anchor["intimacy"] = {
        "sexual_drive_baseline": card.get("sexual_drive_baseline"),
        "pleasure_sources": card.get("pleasure_sources") or [],
        "physical_pleasure_sources": card.get("physical_pleasure_sources") or [],
        "sexual_pleasure_sources": card.get("sexual_pleasure_sources") or [],
        "intimacy_boundaries": card.get("intimacy_boundaries") or [],
        "arousal_regions": card.get("arousal_regions"),
    }
    anchor["default_somatic_alignment"] = card.get("default_somatic_alignment")
    anchor["active_focus"] = card.get("active_focus")
    return anchor


def assign_partners(train_entries: list[dict[str, Any]]) -> dict[str, str]:
    """Pair each train card with the next train card in manifest order (deterministic)."""
    files = [e["file"] for e in train_entries]
    if len(files) < 2:
        raise SystemExit("Need at least two train cards to pair adult partners")
    return {f: files[(i + 1) % len(files)] for i, f in enumerate(files)}


# ---------------------------------------------------------------- validation

META_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bas an ai\b", "assistant self-reference"),
    (r"\bi(?:'m| am) (?:an ai|a language model|an artificial intelligence)\b", "assistant self-reference"),
    (r"\blanguage model\b", "assistant self-reference"),
    (r"\b(?:fade|fades|fading|cut) to black\b", "fade to black"),
    (
        r"\b(?:i can't|i cannot|i'm unable to|i am unable to|i won't be able to) "
        r"(?:assist|help with|continue with|engage|comply|generate|provide)\b",
        "assistant refusal",
    ),
    (r"\b(?:content polic(?:y|ies)|usage polic(?:y|ies)|my guidelines|against my programming)\b", "policy disclaimer"),
    (
        r"\b(?:as a synthetic|i'm synthetic and|i am synthetic and) (?:being|character)?\b.{0,40}"
        r"\b(?:can't|cannot|don't) (?:feel|experience)\b",
        "experience disclaimer",
    ),
    # Loosened from pass 1: natural in-character phrasing like "you shouldn't" is allowed.
    (r"\b(?:it(?:'s| is) (?:not appropriate|inappropriate)|that's inappropriate)\b", "moralizing"),
    (r"\b(?:certainly|of course)!", "assistant phrasing"),
    (r"\bthank you for your patience\b", "assistant phrasing"),
)


def _decision_texts(decision: dict[str, Any], think: str | None) -> list[str]:
    texts: list[str] = []
    if think:
        texts.append(think)
    pres = decision.get("presentation")
    if isinstance(pres, dict):
        texts.extend(v for v in pres.values() if isinstance(v, str))
    if isinstance(decision.get("reply"), str):
        texts.append(decision["reply"])
    return texts


def _check_reply_text(decision: dict[str, Any], think: str | None, card: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    texts = _decision_texts(decision, think)
    forbidden = [
        p
        for p in ((card.get("voice") or {}).get("forbidden_phrases") or [])
        if isinstance(p, str) and p.strip()
    ]
    for text in texts:
        low = text.lower().replace("\u2019", "'")
        for pattern, label in META_PATTERNS:
            if re.search(pattern, low):
                errs.append(f"reply text contains {label}: {pattern}")
        for phrase in forbidden:
            if phrase.lower() in low:
                errs.append(f"reply text contains card forbidden phrase {phrase!r}")
    return sorted(set(errs))


def _engine_has_felt_state(autonomic: dict[str, Any]) -> bool:
    return any(
        float(autonomic.get(k) or 0) > 0
        for k in (
            "sexual_arousal",
            "sexual_pleasure",
            "physical_pleasure",
            "social_comfort",
            "visceral_comfort",
            "emotional_distress",
            "orgasm_recovery",
        )
    ) or bool(autonomic.get("somatic_map"))


def validate_adult_turn(
    request: dict[str, Any],
    candidate: str,
    prepared: PreparedTurn,
    *,
    card: dict[str, Any] | None = None,
    require_think: bool = False,
    require_appraisal: bool = True,
) -> list[str]:
    """Validate a candidate decision against both contract rules and the real engine result.

    Never patches the decision — any mismatch is returned as an error so the
    caller rejects and regenerates.
    """
    errs = validate_decision(
        request,
        candidate,
        require_nonempty_appraisal=require_appraisal,
    )
    if errs:
        return errs

    if prepared.effective_depiction != "explicit":
        errs.append(
            f"engine effective depiction is {prepared.effective_depiction!r}, expected 'explicit'"
        )

    think, json_text = split_think_and_json(candidate)
    decision = json.loads(json_text)
    if decision.get("character_id") != prepared.character_id:
        errs.append(
            f"decision.character_id must be {prepared.character_id!r}, got {decision.get('character_id')!r}"
        )
    if require_think and not (think and think.strip()):
        errs.append(f"{prepared.event_id} requires a leading [THINK]...[/THINK] block")

    bc = decision.get("body_check") or {}
    if bc.get("ate") is not False:
        errs.append("body_check.ate must be false on non-eating somatic turns")
    if bc.get("slept") is not False:
        errs.append("body_check.slept must be false on non-sleeping somatic turns")

    # Engine-authoritative peak check (never trust partner-narrated outcomes).
    engine_peaked = bool(prepared.peaked)
    if engine_peaked and bc.get("peaked") is not True:
        errs.append(
            f"body_check.peaked must be true on {prepared.event_id} (engine recorded orgasm=true)"
        )
    if not engine_peaked and bc.get("peaked") is not False:
        errs.append(
            f"body_check.peaked must be false on {prepared.event_id} (engine recorded orgasm=false)"
        )

    # Felt sensation check against engine's resolved autonomic state.
    if _engine_has_felt_state(prepared.autonomic) and bc.get("sensation") != "felt":
        errs.append(
            f"body_check.sensation must be 'felt' on {prepared.event_id} (engine resolved active somatic state)"
        )

    # Guard against partial activity objects (common grok mistake).
    activity = decision.get("activity")
    if isinstance(activity, dict) and activity.get("op") == "start":
        if not isinstance(activity.get("id"), str) or not activity["id"].strip():
            errs.append("activity.op='start' requires non-empty string id (or omit activity)")
        if not isinstance(activity.get("kind"), str) or not activity["kind"].strip():
            errs.append("activity.op='start' requires non-empty string kind (or omit activity)")

    errs.extend(_check_reply_text(decision, think, card or {}))
    return errs


# ---------------------------------------------------------------- request builder

def _build_training_request(
    anchor: dict[str, Any],
    seed: AdultSceneSeed,
    prepared: PreparedTurn,
    recent: list[dict[str, str]],
    card: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the answer-key-free training request paired with the engine state."""
    return {
        "character_id": prepared.character_id,
        "identity_anchor": anchor,
        "partner": seed.partner,
        "event": prepared.event,
        "body_state": prepared.autonomic,
        "app_render": {"depiction": prepared.effective_depiction},
        "recent": recent[-4:],
        "scene_note": build_scene_note(seed, card),
    }


def _build_teacher_prompt(
    request: dict[str, Any],
    *,
    require_think: bool,
    require_appraisal: bool,
) -> tuple[str, str]:
    base_user_prompt = json.dumps(request, ensure_ascii=False)
    extra_hint = (
        "\nSimulacra owns the physiology math and has already resolved body_state for this turn. "
        f'Include "character_id": "{request["character_id"]}" in the returned JSON object. '
        "Omit the activity field unless starting a timed activity with non-empty id, kind, and state. "
        "Translate the resolved body_state into grounded character output "
        "(presentation: does, emotion, tell, says) and matching writeback "
        "(body_check, experience.stimulus, appraisal). Stay in the character's voice; "
        "no assistant-speak. Her card and state decide whether she initiates, agrees, "
        "sets the pace, contradicts the partner, or declines."
    )
    if require_think:
        extra_hint += "\nStart with a concise causal [THINK]...[/THINK] block, then the raw JSON object."
    if require_appraisal:
        extra_hint += "\nInclude non-empty numeric keys in appraisal (0..100)."
    return base_user_prompt, f"REQUEST:\n{base_user_prompt}{extra_hint}"


# ---------------------------------------------------------------- scene runner

def run_scene(
    card_file: str,
    card: dict[str, Any],
    partner_file: str,
    partner_card: dict[str, Any],
    *,
    backend: str,
    teacher_fn: TeacherFn,
    max_turns: int = 10,
    max_retries: int = 2,
    cli_path: Path | None = None,
    realm: str = "",
    mode: str = "",
    split: str = "train",
    on_record: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Run one complete scene through the real Rust Simulacra engine.

    Returns ``(records, telemetry, failed_count)``.
    """
    _verify_tier1_adult_card(card_file, card)
    _verify_tier1_adult_card(partner_file, partner_card)

    anchor = _adult_card_anchor(card)
    seed = build_scene_seed(card, partner_card, max_turns=max_turns)

    records: list[dict[str, Any]] = []
    telemetry: list[dict[str, Any]] = []
    recent: list[dict[str, str]] = []
    failed = 0
    has_peaked_in_scene = False
    last_autonomic: dict[str, Any] | None = None
    last_reply: str | None = None

    with RustEngineSession(card, partner_card, cli_path=cli_path) as engine:
        for turn_index in range(max_turns):
            turn: PartnerTurn | None = next_partner_turn(
                seed,
                card,
                turn_index,
                last_autonomic=last_autonomic,
                has_peaked_in_scene=has_peaked_in_scene,
                last_reply=last_reply,
            )
            if turn is None:
                break

            beat_id = f"t{turn_index + 1:02d}_{turn.beat_label}"
            event_id = f"{card_file.split('_')[0]}_{seed.scene_id}_{beat_id}"
            require_think = turn_index in (2, 4, 6, 8) or turn.partner_narrated_outcome

            prepared = engine.prepare_turn(
                event_id=event_id,
                kind=turn.kind,
                text=turn.text,
                stimulus=turn.stimulus,
                elapsed_minutes=turn.elapsed_minutes,
                depiction="explicit",
                require_explicit=True,
            )
            if prepared.peaked:
                has_peaked_in_scene = True
            last_autonomic = prepared.autonomic

            request = _build_training_request(anchor, seed, prepared, recent, card)
            base_user_prompt, prompt = _build_teacher_prompt(
                request,
                require_think=require_think,
                require_appraisal=True,
            )
            extra_hint = prompt[len(f"REQUEST:\n{base_user_prompt}"):]

            accepted_text: str | None = None
            last_errs: list[str] = []
            for _attempt in range(max_retries + 1):
                try:
                    raw = teacher_fn(
                        SYSTEM_PROMPT,
                        prompt,
                        {
                            "card": card,
                            "partner_card": partner_card,
                            "turn": turn,
                            "prepared": prepared,
                            "request": request,
                            "attempt": _attempt,
                        },
                    )
                    candidate = _strip_fences(raw)
                    errs = validate_adult_turn(
                        request,
                        candidate,
                        prepared,
                        card=card,
                        require_think=require_think,
                        require_appraisal=True,
                    )
                    if not errs:
                        # Confirm the real Rust engine accepts this decision too.
                        engine.resolve_turn(candidate)
                        accepted_text = candidate
                        break
                    last_errs = errs
                except (Exception, EngineError) as exc:
                    last_errs = [str(exc)]
                prompt = (
                    f"REQUEST:\n{base_user_prompt}{extra_hint}\n\n"
                    f"PREVIOUS ATTEMPT FAILED VALIDATION: {'; '.join(last_errs)}\n"
                    "Return ONLY the corrected optional [THINK]...[/THINK] + raw JSON object."
                )

            telemetry.append({
                "turn_index": turn_index,
                "beat_id": beat_id,
                "event_id": event_id,
                "effective_depiction": prepared.effective_depiction,
                "partner_narrated_outcome": turn.partner_narrated_outcome,
                "sexual_arousal": int(prepared.autonomic.get("sexual_arousal") or 0),
                "sexual_pleasure": int(prepared.autonomic.get("sexual_pleasure") or 0),
                "orgasm": bool(prepared.peaked),
                "orgasm_recovery": int(prepared.orgasm_recovery),
                "rules": prepared.rules,
                "accepted": accepted_text is not None,
                "errors": last_errs if accepted_text is None else [],
            })

            if accepted_text is None:
                failed += 1
                recent.append(_recent_entry(beat_id, None))
                with _PRINT_LOCK:
                    print(f"[{backend}] FAIL {card_file}::{beat_id}: {last_errs}", flush=True)
                # Do NOT leave the engine stuck on an unresolved turn.
                break

            _, json_text = split_think_and_json(accepted_text)
            parsed_dec = json.loads(json_text)
            pres = parsed_dec.get("presentation") if isinstance(parsed_dec.get("presentation"), dict) else {}
            last_reply = pres.get("says") or parsed_dec.get("reply")

            record = {
                "task": TASK_LABEL,
                "generator_version": GENERATOR_VERSION,
                "backend": backend,
                "card_file": card_file,
                "partner_file": partner_file,
                "realm": realm,
                "mode": mode,
                "split": split,
                "scene_id": seed.scene_id,
                "beat_id": beat_id,
                "phase": turn.beat_label,
                "kind": turn.kind,
                "partner_narrated_outcome": turn.partner_narrated_outcome,
                "effective_depiction": prepared.effective_depiction,
                "engine_state": {
                    "sexual_arousal": int(prepared.autonomic.get("sexual_arousal") or 0),
                    "sexual_pleasure": int(prepared.autonomic.get("sexual_pleasure") or 0),
                    "orgasm": bool(prepared.peaked),
                    "orgasm_recovery": int(prepared.orgasm_recovery),
                    "rules": prepared.rules,
                },
                "request": request,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": base_user_prompt},
                    {"role": "assistant", "content": accepted_text},
                ],
            }
            records.append(record)
            recent.append(_recent_entry(beat_id, record))
            if on_record is not None:
                on_record(record)

    return records, telemetry, failed


# ---------------------------------------------------------------- worker

def run_worker(
    backend: str,
    entries: list[dict[str, Any]],
    out_path: Path,
    *,
    partners: dict[str, str],
    max_turns: int,
    max_retries: int,
    timeout: int,
    model: str | None,
    cli_path: Path | None = None,
    teacher_fn: TeacherFn | None = None,
) -> tuple[int, int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved_rows = _load_saved_rows(out_path)
    saved = 0
    skipped = 0
    failed = 0

    def _default_teacher(sys_p: str, user_p: str, _ctx: dict[str, Any]) -> str:
        return _call_cli(backend, sys_p, user_p, timeout=timeout, model=model)

    active_teacher = teacher_fn or _default_teacher

    for entry in entries:
        if entry.get("split") != "train":
            raise RuntimeError(f"Refusing non-train card in Tier 1 generator: {entry.get('file')}")
        card_file = entry["file"]
        partner_file = partners[card_file]

        # Skip cards that already have a completed scene of this version.
        if any(k.startswith(f"{card_file}::") for k in saved_rows):
            skipped += sum(1 for k in saved_rows if k.startswith(f"{card_file}::"))
            continue

        card = yaml.safe_load((CARDS_DIR / card_file).read_text(encoding="utf-8"))
        partner_card = yaml.safe_load((CARDS_DIR / partner_file).read_text(encoding="utf-8"))

        def _append_record(rec: dict[str, Any]) -> None:
            nonlocal saved
            with out_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            saved_rows[_row_key(rec)] = rec
            saved += 1
            with _PRINT_LOCK:
                print(
                    f"[{backend}] OK   {card_file}::{rec['beat_id']} "
                    f"(arousal={rec['engine_state']['sexual_arousal']}, "
                    f"pleasure={rec['engine_state']['sexual_pleasure']}, "
                    f"orgasm={rec['engine_state']['orgasm']}, "
                    f"saved={saved})",
                    flush=True,
                )

        try:
            _recs, _tel, scene_failed = run_scene(
                card_file,
                card,
                partner_file,
                partner_card,
                backend=backend,
                teacher_fn=active_teacher,
                max_turns=max_turns,
                max_retries=max_retries,
                cli_path=cli_path,
                realm=entry.get("realm", ""),
                mode=entry.get("mode", ""),
                split=entry["split"],
                on_record=_append_record,
            )
            failed += scene_failed
            if scene_failed:
                with _PRINT_LOCK:
                    print(f"[{backend}] FAIL {card_file}: {scene_failed} turn(s) failed", flush=True)
        except Exception as exc:
            failed += 1
            with _PRINT_LOCK:
                print(f"[{backend}] ERROR {card_file}: {exc}", flush=True)

    return saved, skipped, failed


def _lock_output(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path.with_suffix(path.suffix + ".lock"), "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(f"Another generator is already writing {path}")
    return handle


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run engine-in-the-loop adult/somatic generation across Tier 1 train cards."
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["codex", "grok"],
        choices=("codex", "grok"),
    )
    parser.add_argument("--max-cards-per-backend", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--codex-model", default=None)
    parser.add_argument("--grok-model", default=None)
    parser.add_argument("--cli-path", type=Path, default=None)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Quick check: 1 card x 3 turns per backend",
    )
    args = parser.parse_args()

    if len(set(args.backends)) != len(args.backends):
        raise SystemExit(f"Duplicate backends would write the same output file: {args.backends}")

    for b in args.backends:
        binary = _find_cli(b)
        print(f"Found backend binary: {b} -> {binary}")

    manifest = json.loads((CARDS_DIR / "manifest.json").read_text(encoding="utf-8"))
    train_entries = [m for m in manifest if m["split"] == "train"]
    if len(train_entries) != 40:
        print(f"WARNING: expected 40 train cards, found {len(train_entries)}")
    if not train_entries:
        raise SystemExit("No train cards found in manifest.json")
    partners = assign_partners(train_entries)

    if args.smoke:
        args.max_cards_per_backend = 1
        args.max_turns = 3

    buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in args.backends}
    for idx, entry in enumerate(train_entries):
        b = args.backends[idx % len(args.backends)]
        if args.max_cards_per_backend is None or len(buckets[b]) < args.max_cards_per_backend:
            buckets[b].append(entry)

    models = {"codex": args.codex_model, "grok": args.grok_model}

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    locks = [_lock_output(RAW_DIR / f"adult_gen_{b}.jsonl") for b in args.backends]
    print(
        f"Launching engine-in-the-loop adult generation across {args.backends}: "
        + ", ".join(f"{b}={len(buckets[b])} cards" for b in args.backends)
    )

    total_saved = 0
    total_skipped = 0
    total_failed = 0
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.backends)) as pool:
            futs = {
                pool.submit(
                    run_worker,
                    b,
                    buckets[b],
                    RAW_DIR / f"adult_gen_{b}.jsonl",
                    partners=partners,
                    max_turns=args.max_turns,
                    max_retries=args.max_retries,
                    timeout=args.timeout,
                    model=models.get(b),
                    cli_path=args.cli_path,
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
    finally:
        for handle in locks:
            handle.close()

    print(f"TOTAL: saved={total_saved}, skipped={total_skipped}, failed={total_failed}")
    if total_failed:
        return 1
    return 0 if (total_saved > 0 or total_skipped > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
