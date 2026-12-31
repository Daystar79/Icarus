"""Dynamic Simulacra contract loader and decision validator.

Loads authoritative schema rules directly from ``../Simulacra`` (configurable
via ``SIMULACRA_PATH``) so Icarus training data never drifts from Simulacra's
current ``resolve()``, ``turn_schema()``, and ``render_presentation()`` contract.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SIMULACRA_PATH = REPO_ROOT.parent / "Simulacra"

THINK_BLOCK_RE = re.compile(r"^\s*\[THINK\](.*?)\[/THINK\]\s*(.*)$", re.DOTALL)
FORBIDDEN_TOKENS = ("<think>", "</think>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "<s>", "</s>")
BODY_CHECK_KEYS = ("ate", "slept", "sensation", "peaked")
PRESENTATION_KEYS = ("does", "emotion", "tell", "says")
APPRAISAL_KEYS = ("interest", "attraction", "disgust", "unease", "uncertainty")


def simulacra_path() -> Path:
    return Path(os.environ.get("SIMULACRA_PATH", str(DEFAULT_SIMULACRA_PATH))).resolve()


def simulacra_cli_path() -> Path | None:
    """Return the compiled release ``simulacra-cli`` binary if present."""
    env_cli = os.environ.get("SIMULACRA_CLI")
    if env_cli:
        cand = Path(env_cli).resolve()
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    root = simulacra_path()
    for rel in ("target/release/simulacra-cli", "rust/target/release/simulacra-cli"):
        cand = root / rel
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def validate_with_rust(event_id: str, json_text: str) -> list[str]:
    """Validate raw decision JSON via compiled Rust ``simulacra-cli`` when available."""
    cli = simulacra_cli_path()
    if cli is None or not event_id:
        return []
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        tmp.write(json_text)
        tmp_path = Path(tmp.name)
    try:
        res = subprocess.run(
            [str(cli), "validate-decision", "--event-id", str(event_id), str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode != 0:
            msg = (res.stderr or res.stdout).strip() or f"exit code {res.returncode}"
            return [f"Rust validate-decision failed: {msg}"]
        return []
    finally:
        tmp_path.unlink(missing_ok=True)


def _import_simulacra():
    root = simulacra_path()
    scripts_dir = root / "scripts"
    if not scripts_dir.is_dir():
        raise FileNotFoundError(f"Simulacra scripts directory not found at {scripts_dir}")
    scripts_str = str(scripts_dir)
    if scripts_str not in sys.path:
        sys.path.insert(0, scripts_str)
    from golem_loop_modules import decision_packet, lifecycle  # type: ignore

    return lifecycle, decision_packet


def turn_schema(request: dict[str, Any]) -> dict[str, Any]:
    """Return Simulacra's authoritative JSON Schema for the given request."""
    lifecycle, _ = _import_simulacra()
    return lifecycle.turn_schema(request)


def body_stimulus_fields() -> set[str]:
    """Return Simulacra's authoritative BODY_STIMULUS_FIELDS set."""
    _, decision_packet = _import_simulacra()
    return set(decision_packet.BODY_STIMULUS_FIELDS)


def split_think_and_json(text: str) -> tuple[str | None, str]:
    """Split optional leading ``[THINK]...[/THINK]`` block from raw JSON text."""
    for token in FORBIDDEN_TOKENS:
        if token in text:
            raise ValueError(f"Forbidden token {token!r} found in assistant content")
    match = THINK_BLOCK_RE.match(text)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    return None, text.strip()


def validate_decision(
    request: dict[str, Any],
    assistant_text: str,
    *,
    require_nonempty_appraisal: bool = False,
    use_rust: bool = False,
) -> list[str]:
    """Validate one assistant turn against Simulacra's live contract.

    Returns a list of error strings (empty list means valid).
    """
    errors: list[str] = []
    try:
        _, json_text = split_think_and_json(assistant_text)
    except ValueError as exc:
        return [str(exc)]

    try:
        decision = json.loads(json_text)
    except json.JSONDecodeError as exc:
        return [f"Invalid JSON: {exc.msg} at pos {exc.pos}"]

    if not isinstance(decision, dict):
        return ["Decision JSON must be an object"]

    schema = turn_schema(request)
    allowed_keys = set(schema.get("properties", {}).keys())
    unknown = sorted(set(decision.keys()) - allowed_keys)
    if unknown:
        errors.append(f"Unknown decision keys: {unknown}")

    event = request.get("event") or {}
    expected_id = event.get("id")
    if decision.get("id") != expected_id:
        errors.append(f"id mismatch: expected {expected_id!r}, got {decision.get('id')!r}")

    # body_check: required with all 4 Simulacra fields
    body_check = decision.get("body_check")
    if not isinstance(body_check, dict):
        errors.append("Missing or non-object body_check")
    else:
        for key in BODY_CHECK_KEYS:
            if key not in body_check:
                errors.append(f"body_check missing required key {key!r}")
        for key in ("ate", "slept", "peaked"):
            if key in body_check and not isinstance(body_check[key], bool):
                errors.append(f"body_check.{key} must be bool")
        if body_check.get("sensation") not in ("none", "felt"):
            errors.append(f"body_check.sensation must be 'none' or 'felt', got {body_check.get('sensation')!r}")

        exp = decision.get("experience") if isinstance(decision.get("experience"), dict) else {}
        stim = exp.get("stimulus") if isinstance(exp.get("stimulus"), dict) else {}
        stim_fields = body_stimulus_fields()
        if body_check.get("sensation") == "felt" and not (set(stim.keys()) & stim_fields):
            errors.append("body_check.sensation='felt' requires a bodily field in experience.stimulus")
        has_food = "food_intake" in stim and stim.get("food_intake") is not None
        if body_check.get("ate") is False and has_food:
            errors.append("body_check.ate=false conflicts with experience.stimulus.food_intake")

    # presentation rules (split does/emotion/tell/says; no legacy 'feels')
    presentation = decision.get("presentation")
    if presentation is not None:
        if not isinstance(presentation, dict):
            errors.append("presentation must be an object")
        else:
            if "feels" in presentation:
                errors.append("presentation uses legacy 'feels'; use 'emotion' and 'tell'")
            bad_pres = sorted(set(presentation.keys()) - set(PRESENTATION_KEYS))
            if bad_pres:
                errors.append(f"Unknown presentation keys: {bad_pres}")
            if event.get("trigger") == "behavior_timer" and "says" in presentation:
                errors.append("presentation.says is forbidden on behavior_timer turns")

    # silent timer rule
    if event.get("trigger") == "behavior_timer" and "reply" in decision:
        errors.append("reply is forbidden on behavior_timer turns")

    # appraisal bounds & optional non-empty enforcement
    appraisal = decision.get("appraisal")
    if appraisal is not None:
        if not isinstance(appraisal, dict):
            errors.append("appraisal must be an object")
        elif len(appraisal) == 0 and require_nonempty_appraisal:
            errors.append("appraisal must not be empty ({})")
        else:
            for key, value in appraisal.items():
                if key not in APPRAISAL_KEYS:
                    errors.append(f"Unknown appraisal key: {key!r}")
                elif not isinstance(value, (int, float)) or isinstance(value, bool) or not (0 <= value <= 100):
                    errors.append(f"appraisal.{key} must be a number in 0..100")

    # activity coupling
    activity = decision.get("activity")
    if activity is not None:
        if not isinstance(activity, dict):
            errors.append("activity must be an object")
        else:
            op = activity.get("op")
            if op is not None and op not in ("start", "complete", "extend", "interrupt", "resume"):
                errors.append(f"Invalid activity.op: {op!r}")
            state = activity.get("state")
            if state is not None and state not in ("awake", "resting", "sleeping"):
                errors.append(f"Invalid activity.state: {state!r}")
            exp = decision.get("experience") if isinstance(decision.get("experience"), dict) else {}
            stim = exp.get("stimulus") if isinstance(exp.get("stimulus"), dict) else {}
            if op == "start" and "food_intake" in stim:
                errors.append("experience.stimulus.food_intake must not be set on activity.op='start'")

    if use_rust and event.get("id") and not errors:
        errors.extend(validate_with_rust(str(event["id"]), json_text))

    return errors
