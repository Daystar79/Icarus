#!/usr/bin/env python3
"""
batch_runner.py — Automated, Resumable Multi-Teacher Batch Runner for sim_arena
===============================================================================
Scales Tier 1 synthetic Simulacra / Golem data generation across any
OpenAI-compatible teacher API (Gemini, OpenAI, Grok, OpenRouter, local
llama-server / LM Studio).

Features:
- Provider presets (`--provider gemini|openai|grok|openrouter|local|lmstudio`)
  with automatic `.env` loading and full CLI overrides.
- Parallel episode execution (`--workers N`) with isolated per-episode SQLite DBs.
- True resumability via `_complete.json` markers (cleans partial crashed runs
  automatically; never aborts the whole batch on a single failed episode).
- Exponential backoff + `Retry-After` handling for HTTP 429 / 5xx / timeouts.
- Validation-feedback retries when `golem_loop.resolve()` rejects a decision.
- Multi-pass card rotation (`--repeats N`) to multiply distinct episodes from
  existing cards and scenarios without duplicating `(card_a, card_b, scenario)`.
- Automatic validated export to `training_data/*.jsonl` via `export_golem_logs.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = SCRIPT_DIR.parent
REPO_ROOT = TRAINING_DIR.parent

for p in (SCRIPT_DIR, TRAINING_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import export_golem_logs  # noqa: E402
import sim_arena  # noqa: E402


@dataclass(frozen=True)
class ProviderPreset:
    name: str
    api_base: str
    api_key_env: str
    default_model: str
    fallback_key: str = ""
    supports_json_mode: bool = True


PROVIDER_PRESETS: Dict[str, ProviderPreset] = {
    "gemini": ProviderPreset(
        name="gemini",
        api_base="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env="GEMINI_API_KEY",
        default_model="gemini-2.5-flash",
    ),
    "openai": ProviderPreset(
        name="openai",
        api_base="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        default_model="gpt-4.1-mini",
    ),
    "grok": ProviderPreset(
        name="grok",
        api_base="https://api.x.ai/v1",
        api_key_env="XAI_API_KEY",
        default_model="grok-3-mini",
    ),
    "openrouter": ProviderPreset(
        name="openrouter",
        api_base="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        default_model="x-ai/grok-3-mini",
    ),
    "local": ProviderPreset(
        name="local",
        api_base="http://127.0.0.1:8080/v1",
        api_key_env="LOCAL_API_KEY",
        default_model="local-model",
        fallback_key="local",
        supports_json_mode=False,
    ),
    "lmstudio": ProviderPreset(
        name="lmstudio",
        api_base="http://127.0.0.1:1234/v1",
        api_key_env="LMSTUDIO_API_KEY",
        default_model="local-model",
        fallback_key="lm-studio",
        supports_json_mode=False,
    ),
    "codex-cli": ProviderPreset(
        name="codex-cli",
        api_base="cli://codex",
        api_key_env="CODEX_CLI_UNUSED",
        default_model="codex-cli",
        fallback_key="cli",
        supports_json_mode=False,
    ),
    "grok-cli": ProviderPreset(
        name="grok-cli",
        api_base="cli://grok",
        api_key_env="GROK_CLI_UNUSED",
        default_model="grok-cli",
        fallback_key="cli",
        supports_json_mode=False,
    ),
    "vibe-cli": ProviderPreset(
        name="vibe-cli",
        api_base="cli://vibe",
        api_key_env="VIBE_CLI_UNUSED",
        default_model="vibe-cli",
        fallback_key="cli",
        supports_json_mode=False,
    ),
    "agy-cli": ProviderPreset(
        name="agy-cli",
        api_base="cli://agy",
        api_key_env="AGY_CLI_UNUSED",
        default_model="agy-cli",
        fallback_key="cli",
        supports_json_mode=False,
    ),
}

RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}

TEACHER_SYSTEM_PROMPT = (
    "You are running a consenting adult character inside Simulacra/Golem. "
    "Read identity_anchor, body, emotions, maintenance_needs, scene_time, current_goals, recent, goal_guidance, and reply_guidance. "
    "Never invent physiological numbers, never leak engine jargon (polyvagal, Z1-Z6, "
    "reactive/deliberative regime, mask_strain, psychosomatic, salience, somatic_map), "
    "never copy 8+ consecutive words from card description fields, never calmly concede under acute stress/arousal, "
    "and never assert an emotion contradicting the dominant felt emotion. "
    "Keep host_notes and recalled_memories private unless the character chooses to disclose them. "
    "Respond ONLY with a single valid JSON object matching golem_loop.resolve() "
    "(required: id matching event.id; usually action + reply for incoming turns; "
    "omit optional keys when they do not genuinely apply to this turn! "
    "Optional keys when warranted: character_id, outcome, appraisal [0..100 for interest/attraction/disgust/unease/uncertainty], "
    "experience, activity [op in start/complete/extend/interrupt/resume], "
    "goal_events [object keyed by goal ID; each requires non-empty 'evidence'; if 'choice' is supplied it must be exactly 'pursued', 'passed', or 'prevented'; if 'status' is supplied it must be active/blocked/dormant/completed/abandoned; optional amendment fields: objective, motivation, horizon, progress, commitment], "
    "motivation_events [object keyed by motivation ID, each requiring non-empty 'evidence' + reason/strength/status], "
    "plans, learning [{topic, observation}], remember [{id, kind, summary, reason, cues}], dialect, dream, notebook). "
    "You may include an optional '_think' string key for brief private in-character reasoning."
)


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: str
    pass_idx: int
    scenario_idx: int
    card_a: Path
    card_b: Path
    scenario: Dict[str, Any]
    turns: int
    turn_minutes: int


@dataclass
class EpisodeResult:
    episode_id: str
    status: str  # "completed" | "skipped" | "failed"
    session_dir: Path
    turns_resolved: int = 0
    elapsed_sec: float = 0.0
    error: str = ""


def load_dotenv(path: Path) -> None:
    """Loads KEY=VALUE pairs from a .env file without overriding existing env vars."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key and key not in os.environ:
            os.environ[key] = val


def parse_teacher_response(raw_content: str) -> Dict[str, Any]:
    """Extracts a decision dict from teacher output, preserving optional [THINK] as _think."""
    text = raw_content.strip()
    think_text: Optional[str] = None

    if text.startswith("[THINK]"):
        end_idx = text.find("[/THINK]")
        if end_idx != -1:
            think_text = text[len("[THINK]") : end_idx].strip()
            text = text[end_idx + len("[/THINK]") :].strip()

    # Strip markdown code fences if present
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
        else:
            text = "\n".join(lines[1:]).strip()

    decision: Optional[Dict[str, Any]] = None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            decision = parsed
    except json.JSONDecodeError:
        # Fallback: extract outermost JSON object if wrapper prose leaked around it
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                decision = parsed

    if decision is None:
        raise ValueError(f"Teacher response did not contain a JSON object: {raw_content[:160]!r}")

    if think_text and "_think" not in decision:
        decision["_think"] = think_text
    return decision


def build_episode_schedule(
    cards: Sequence[Path],
    scenarios: Sequence[Dict[str, Any]],
    *,
    repeats: int = 1,
    seed: int = 42,
    default_turns: int = 12,
    turns_override: Optional[int] = None,
    offset: int = 0,
    max_episodes: Optional[int] = None,
) -> List[EpisodeSpec]:
    """Builds a deterministic schedule of unique (card_a, card_b, scenario) episodes."""
    if len(cards) < 2:
        raise ValueError("Need at least 2 character cards")
    if not scenarios:
        raise ValueError("Need at least 1 scenario")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    rng = random.Random(seed)
    n_cards = len(cards)
    seen_triples = set()
    schedule: List[EpisodeSpec] = []

    for pass_idx in range(1, repeats + 1):
        # Generate a deterministic permutation of card indices per pass
        order = list(range(n_cards))
        if pass_idx > 1:
            rng.shuffle(order)

        for s_idx, sc in enumerate(scenarios, 1):
            # Pick a distinct pair that hasn't already run this scenario
            chosen_pair: Optional[Tuple[int, int]] = None
            for attempt in range(n_cards * 2):
                a_i = order[(s_idx - 1 + attempt) % n_cards]
                b_offset = (pass_idx * 3 + attempt + 1) % n_cards
                if b_offset == 0:
                    b_offset = 1
                b_i = order[(s_idx - 1 + b_offset) % n_cards]
                if a_i == b_i:
                    b_i = order[(a_i + 1) % n_cards]
                triple = (a_i, b_i, s_idx)
                if triple not in seen_triples:
                    seen_triples.add(triple)
                    chosen_pair = (a_i, b_i)
                    break

            if chosen_pair is None:
                continue

            card_a = cards[chosen_pair[0]]
            card_b = cards[chosen_pair[1]]
            turns = turns_override if turns_override is not None else int(sc.get("turns", default_turns))
            turn_minutes = int(sc.get("turn_minutes", 2))
            ep_id = f"p{pass_idx:02d}_s{s_idx:04d}_{card_a.stem}_{card_b.stem}"
            schedule.append(
                EpisodeSpec(
                    episode_id=ep_id,
                    pass_idx=pass_idx,
                    scenario_idx=s_idx,
                    card_a=card_a,
                    card_b=card_b,
                    scenario=sc,
                    turns=turns,
                    turn_minutes=turn_minutes,
                )
            )

    if offset > 0:
        schedule = schedule[offset:]
    if max_episodes is not None and max_episodes >= 0:
        schedule = schedule[:max_episodes]
    return schedule


def _find_cli_binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    extra_candidates = {
        "grok": [Path.home() / ".grok" / "bin" / "grok"],
        "codex": [Path("/usr/bin/codex"), Path.home() / ".local" / "bin" / "codex"],
        "vibe": [Path("/usr/bin/vibe"), Path.home() / ".local" / "bin" / "vibe"],
        "agy": [Path("/usr/bin/agy"), Path.home() / ".local" / "bin" / "agy"],
    }
    for cand in extra_candidates.get(name, []):
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(f"CLI binary '{name}' not found on PATH")


def call_cli_teacher(
    *,
    cli_name: str,
    model: str,
    pending: Dict[str, Any],
    timeout: int = 180,
    retry_feedback: Optional[str] = None,
) -> Dict[str, Any]:
    """Invokes a local headless AI CLI (`codex` or `grok`) without requiring API keys."""
    binary = _find_cli_binary(cli_name)
    user_payload = json.dumps(pending, ensure_ascii=False)
    if retry_feedback:
        user_payload += (
            f"\n\nYour previous JSON decision was rejected by golem_loop.resolve(): {retry_feedback}. "
            "Return ONLY a corrected, valid JSON object matching event.id."
        )

    if cli_name == "codex":
        full_prompt = f"{TEACHER_SYSTEM_PROMPT}\n\nPending request JSON:\n{user_payload}"
        with tempfile.NamedTemporaryFile(prefix="icarus-codex-", suffix=".json", delete=False) as tf:
            out_path = Path(tf.name)
        try:
            cmd = [
                binary,
                "exec",
                "--ephemeral",
                "--sandbox",
                "read-only",
                "--color",
                "never",
                "-o",
                str(out_path),
            ]
            if model and model != "codex-cli":
                cmd.extend(["-m", model])
            cmd.append(full_prompt)
            res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
            if res.returncode != 0:
                raise RuntimeError(f"codex exec failed ({res.returncode}): {res.stderr[-600:]} {res.stdout[-600:]}")
            content = out_path.read_text(encoding="utf-8").strip()
            if not content:
                raise ValueError("Empty output from codex exec")
            return parse_teacher_response(content)
        finally:
            out_path.unlink(missing_ok=True)

    if cli_name == "grok":
        with tempfile.NamedTemporaryFile(prefix="icarus-grok-", suffix=".txt", mode="w", encoding="utf-8", delete=False) as pf:
            pf.write(f"Pending request JSON:\n{user_payload}\n")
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
                TEACHER_SYSTEM_PROMPT,
                "--prompt-file",
                str(prompt_path),
            ]
            if model and model != "grok-cli":
                cmd.extend(["-m", model])
            res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
            if res.returncode != 0:
                raise RuntimeError(f"grok cli failed ({res.returncode}): {res.stderr[-600:]} {res.stdout[-600:]}")
            content = res.stdout.strip()
            if not content:
                raise ValueError("Empty output from grok cli")
            return parse_teacher_response(content)
        finally:
            prompt_path.unlink(missing_ok=True)

    if cli_name == "vibe":
        with tempfile.NamedTemporaryFile(prefix="icarus-vibe-sys-", suffix=".txt", mode="w", encoding="utf-8", delete=False) as sf:
            sf.write(TEACHER_SYSTEM_PROMPT + "\n")
            sys_path = Path(sf.name)
        with tempfile.NamedTemporaryFile(prefix="icarus-vibe-prompt-", suffix=".txt", mode="w", encoding="utf-8", delete=False) as pf:
            pf.write(f"Pending request JSON:\n{user_payload}\n")
            prompt_path = Path(pf.name)
        try:
            cmd = [
                binary,
                "--workdir",
                tempfile.gettempdir(),
                "--system-prompt-file",
                str(sys_path),
                "--prompt-file",
                str(prompt_path),
                "--output",
                "text",
                "--max-turns",
                "1",
            ]
            if model and model != "vibe-cli":
                cmd.extend(["--model", model])
            res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
            if res.returncode != 0:
                raise RuntimeError(f"vibe cli failed ({res.returncode}): {res.stderr[-600:]} {res.stdout[-600:]}")
            content = res.stdout.strip()
            if not content:
                raise ValueError("Empty output from vibe cli")
            return parse_teacher_response(content)
        finally:
            sys_path.unlink(missing_ok=True)
            prompt_path.unlink(missing_ok=True)

    if cli_name == "agy":
        full_prompt = f"{TEACHER_SYSTEM_PROMPT}\n\nPending request JSON:\n{user_payload}"
        cmd = [
            binary,
            "--output-format",
            "text",
            "--disable-slash-commands",
            "--effort",
            "low",
            "--sandbox",
        ]
        if model and model != "agy-cli":
            cmd.extend(["--model", model])
        cmd.extend(["--print", full_prompt])
        res = subprocess.run(
            cmd,
            cwd=tempfile.gettempdir(),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if res.returncode != 0:
            raise RuntimeError(f"agy cli failed ({res.returncode}): {res.stderr[-600:]} {res.stdout[-600:]}")
        content = res.stdout.strip()
        if not content:
            raise ValueError("Empty output from agy cli")
        return parse_teacher_response(content)

    raise ValueError(f"Unsupported CLI teacher backend: {cli_name}")


def call_teacher_with_backoff(
    *,
    api_base: str,
    api_key: str,
    model: str,
    pending: Dict[str, Any],
    temperature: float = 0.75,
    timeout: int = 120,
    max_http_retries: int = 5,
    base_backoff: float = 2.0,
    use_json_mode: bool = False,
    retry_feedback: Optional[str] = None,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Calls an OpenAI-compatible teacher endpoint (or local CLI backend) with backoff."""
    if api_base.startswith("cli://"):
        cli_name = api_base[len("cli://") :].strip()
        return call_cli_teacher(
            cli_name=cli_name,
            model=model,
            pending=pending,
            timeout=max(timeout, 180),
            retry_feedback=retry_feedback,
        )
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(pending, ensure_ascii=False)},
    ]
    if retry_feedback:
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Your previous JSON decision was rejected by golem_loop.resolve(): {retry_feedback}. "
                    "Return ONLY a corrected, valid JSON object matching event.id."
                ),
            }
        )

    payload: Dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "messages": messages,
    }
    if use_json_mode:
        payload["response_format"] = {"type": "json_object"}

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if extra_headers:
        headers.update(extra_headers)

    url = f"{api_base.rstrip('/')}/chat/completions"
    last_err: Optional[Exception] = None

    for attempt in range(max_http_retries + 1):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Empty content returned by teacher API")
            return parse_teacher_response(content)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            # Auto-fallback if provider rejects response_format=json_object
            if e.code == 400 and use_json_mode and "response_format" in payload:
                payload.pop("response_format", None)
                use_json_mode = False
                continue
            last_err = RuntimeError(f"Teacher API HTTP {e.code}: {body[:400]}")
            if e.code not in RETRYABLE_HTTP_CODES or attempt >= max_http_retries:
                raise last_err from e
            retry_after = e.headers.get("Retry-After") if e.headers else None
            if retry_after and re.fullmatch(r"\d+(\.\d+)?", retry_after.strip()):
                sleep_s = float(retry_after.strip())
            else:
                sleep_s = base_backoff * (2 ** attempt) + random.uniform(0.0, 1.0)
            time.sleep(min(sleep_s, 60.0))
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = RuntimeError(f"Teacher API network error: {e}")
            if attempt >= max_http_retries:
                raise last_err from e
            sleep_s = base_backoff * (2 ** attempt) + random.uniform(0.0, 1.0)
            time.sleep(min(sleep_s, 60.0))

    raise last_err or RuntimeError("Teacher API call failed")


def step_and_resolve_resilient(
    gl,
    db_path: Path,
    sim_now: datetime,
    *,
    api_base: str,
    api_key: str,
    model: str,
    temperature: float,
    timeout: int,
    max_decision_retries: int,
    use_json_mode: bool,
    delay_seconds: float,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    """Advances a character DB, requests a teacher decision, and retries with error feedback."""
    with gl.transaction(db_path) as conn:
        config = gl.runtime_config(conn)
        gl.advance(conn, config, sim_now, allow_idle=True)
        pending = gl.pending_request(conn)
    if pending is None:
        return None

    teacher_packet = gl.decision_context(pending) if hasattr(gl, "decision_context") else pending
    feedback: Optional[str] = None
    last_err: Optional[Exception] = None
    for _ in range(max_decision_retries + 1):
        if delay_seconds > 0:
            time.sleep(delay_seconds)
        try:
            decision = call_teacher_with_backoff(
                api_base=api_base,
                api_key=api_key,
                model=model,
                pending=teacher_packet,
                temperature=temperature,
                timeout=timeout,
                use_json_mode=use_json_mode,
                retry_feedback=feedback,
                extra_headers=extra_headers,
            )
            decision["id"] = pending["event"]["id"]
            with gl.transaction(db_path) as conn:
                config = gl.runtime_config(conn)
                gl.resolve(conn, decision, config["history"], sim_now)
            return decision
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            feedback = str(exc)

    raise RuntimeError(f"Failed to resolve {pending['event']['id']} after retries: {last_err}")


def run_episode(
    gl,
    spec: EpisodeSpec,
    out_dir: Path,
    *,
    start_at: str,
    api_base: str,
    api_key: str,
    model: str,
    provider_name: str,
    temperature: float,
    timeout: int,
    max_decision_retries: int,
    use_json_mode: bool,
    delay_seconds: float,
    clean_partial: bool = True,
    extra_headers: Optional[Dict[str, str]] = None,
) -> EpisodeResult:
    """Runs one isolated two-character episode with completion marker tracking."""
    sess_dir = out_dir / spec.episode_id
    complete_marker = sess_dir / "_complete.json"
    error_marker = sess_dir / "_error.json"

    if complete_marker.exists():
        return EpisodeResult(
            episode_id=spec.episode_id,
            status="skipped",
            session_dir=sess_dir,
        )

    t0 = time.monotonic()
    sess_dir.mkdir(parents=True, exist_ok=True)
    db_a = sess_dir / "char_a.sqlite3"
    db_b = sess_dir / "char_b.sqlite3"

    if clean_partial:
        for stale in (db_a, db_b, error_marker):
            if stale.exists():
                stale.unlink()

    try:
        gl.initialize_character(db_a, spec.card_a, idle_seconds=1800)
        gl.initialize_character(db_b, spec.card_b, idle_seconds=1800)

        sim_now = sim_arena.parse_iso_utc(start_at)
        prefix = f"p{spec.pass_idx:02d}s{spec.scenario_idx:04d}"
        turns_resolved = 0

        world_stimulus = spec.scenario.get("world_stimulus")
        if world_stimulus:
            with gl.transaction(db_a) as conn:
                cfg = gl.runtime_config(conn)
                gl.enqueue(
                    conn,
                    {
                        "id": f"{prefix}_w00_a",
                        "kind": "world",
                        "context": "Environmental shift.",
                        "stimulus": world_stimulus,
                        "at": sim_now.isoformat(),
                    },
                    cfg["history"],
                    sim_now,
                )
            res = step_and_resolve_resilient(
                gl,
                db_a,
                sim_now,
                api_base=api_base,
                api_key=api_key,
                model=model,
                temperature=temperature,
                timeout=timeout,
                max_decision_retries=max_decision_retries,
                use_json_mode=use_json_mode,
                delay_seconds=delay_seconds,
                extra_headers=extra_headers,
            )
            if res is not None:
                turns_resolved += 1
            sim_now += timedelta(minutes=1)

        first_event: Dict[str, Any] = {
            "id": f"{prefix}_t00_a",
            "kind": "incoming",
            "context": spec.scenario["opener"],
            "at": sim_now.isoformat(),
        }
        host_notes = spec.scenario.get("host_notes", "")
        if host_notes:
            first_event["host_notes"] = host_notes

        with gl.transaction(db_a) as conn:
            cfg = gl.runtime_config(conn)
            gl.enqueue(conn, first_event, cfg["history"], sim_now)

        for turn in range(1, spec.turns + 1):
            active_db, other_db, _tag, other_tag = (
                (db_a, db_b, "a", "b") if turn % 2 == 1 else (db_b, db_a, "b", "a")
            )
            decision = step_and_resolve_resilient(
                gl,
                active_db,
                sim_now,
                api_base=api_base,
                api_key=api_key,
                model=model,
                temperature=temperature,
                timeout=timeout,
                max_decision_retries=max_decision_retries,
                use_json_mode=use_json_mode,
                delay_seconds=delay_seconds,
                extra_headers=extra_headers,
            )
            if decision is None:
                continue
            turns_resolved += 1
            reply = str(decision.get("reply", "")).strip()
            sim_now += timedelta(minutes=spec.turn_minutes)
            if reply:
                with gl.transaction(other_db) as conn:
                    cfg = gl.runtime_config(conn)
                    gl.enqueue(
                        conn,
                        {
                            "id": f"{prefix}_t{turn:02d}_{other_tag}",
                            "kind": "incoming",
                            "context": reply,
                            "at": sim_now.isoformat(),
                        },
                        cfg["history"],
                        sim_now,
                    )
            else:
                sim_now += timedelta(minutes=30)

            # Periodic idle / autonomous wake every 6 turns
            if turn % 6 == 0:
                sim_now += timedelta(hours=2)
                if step_and_resolve_resilient(
                    gl,
                    db_a,
                    sim_now,
                    api_base=api_base,
                    api_key=api_key,
                    model=model,
                    temperature=temperature,
                    timeout=timeout,
                    max_decision_retries=max_decision_retries,
                    use_json_mode=use_json_mode,
                    delay_seconds=delay_seconds,
                    extra_headers=extra_headers,
                ) is not None:
                    turns_resolved += 1
                sim_now += timedelta(minutes=5)
                if step_and_resolve_resilient(
                    gl,
                    db_b,
                    sim_now,
                    api_base=api_base,
                    api_key=api_key,
                    model=model,
                    temperature=temperature,
                    timeout=timeout,
                    max_decision_retries=max_decision_retries,
                    use_json_mode=use_json_mode,
                    delay_seconds=delay_seconds,
                    extra_headers=extra_headers,
                ) is not None:
                    turns_resolved += 1

        elapsed = round(time.monotonic() - t0, 2)
        meta = {
            "episode_id": spec.episode_id,
            "provider": provider_name,
            "model": model,
            "pass_idx": spec.pass_idx,
            "scenario_idx": spec.scenario_idx,
            "card_a": spec.card_a.name,
            "card_b": spec.card_b.name,
            "turns_requested": spec.turns,
            "turns_resolved": turns_resolved,
            "elapsed_sec": elapsed,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        complete_marker.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return EpisodeResult(
            episode_id=spec.episode_id,
            status="completed",
            session_dir=sess_dir,
            turns_resolved=turns_resolved,
            elapsed_sec=elapsed,
        )
    except Exception as exc:  # noqa: BLE001
        elapsed = round(time.monotonic() - t0, 2)
        err_meta = {
            "episode_id": spec.episode_id,
            "provider": provider_name,
            "model": model,
            "error": str(exc),
            "elapsed_sec": elapsed,
            "failed_at": datetime.now(timezone.utc).isoformat(),
        }
        error_marker.write_text(json.dumps(err_meta, indent=2), encoding="utf-8")
        return EpisodeResult(
            episode_id=spec.episode_id,
            status="failed",
            session_dir=sess_dir,
            elapsed_sec=elapsed,
            error=str(exc),
        )


def export_completed_sessions(
    out_dir: Path,
    export_path: Path,
    *,
    compact_ratio: float = 0.80,
    seed: int = 42,
    simulacra_dir: Path = export_golem_logs.DEFAULT_SIMULACRA_DIR,
) -> Tuple[int, int, int]:
    """Exports only episodes with `_complete.json` markers into a validated SFT JSONL."""
    rng = random.Random(seed)
    projector = export_golem_logs.load_decision_context_projector(simulacra_dir)
    completed_dbs: List[Path] = []
    for marker in sorted(out_dir.glob("*/_complete.json")):
        sess_dir = marker.parent
        for db_name in ("char_a.sqlite3", "char_b.sqlite3"):
            db_path = sess_dir / db_name
            if db_path.is_file():
                completed_dbs.append(db_path)

    all_records: List[Dict[str, Any]] = []
    total_rejected = 0
    for db_path in completed_dbs:
        recs, rej = export_golem_logs.export_database(
            db_path,
            rng,
            compact_ratio,
            packet_format="decision_context",
            projector=projector,
        )
        all_records.extend(recs)
        total_rejected += rej

    export_path.parent.mkdir(parents=True, exist_ok=True)
    with open(export_path, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return len(completed_dbs), len(all_records), total_rejected


def resolve_provider_settings(args: argparse.Namespace) -> Tuple[str, str, str, str, bool]:
    """Resolves (provider_name, api_base, api_key, model, use_json_mode) from preset + CLI overrides."""
    preset = PROVIDER_PRESETS[args.provider]
    api_base = args.api_base or preset.api_base
    api_key_env = args.api_key_env or preset.api_key_env
    api_key = args.api_key or os.environ.get(api_key_env, "") or preset.fallback_key
    model = args.model or preset.default_model
    use_json_mode = bool(args.json_mode and preset.supports_json_mode)
    return preset.name, api_base, api_key, model, use_json_mode


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated, resumable multi-teacher batch runner for Simulacra / Golem data generation"
    )
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDER_PRESETS.keys()),
        default="gemini",
        help="Teacher API preset (default: gemini)",
    )
    parser.add_argument("--api-base", default="", help="Override OpenAI-compatible API base URL")
    parser.add_argument("--api-key", default="", help="Override API key directly")
    parser.add_argument("--api-key-env", default="", help="Override environment variable name for API key")
    parser.add_argument("--model", default="", help="Override model ID")
    parser.add_argument("--dotenv", type=Path, default=REPO_ROOT / ".env", help="Optional .env file to load")

    parser.add_argument(
        "--simulacra-dir",
        type=Path,
        default=sim_arena.DEFAULT_SIMULACRA_DIR,
        help="Path to Simulacra checkout",
    )
    parser.add_argument(
        "--cards-dir",
        type=Path,
        default=SCRIPT_DIR / "cards",
        help="Directory of synthetic adult *.yaml character cards",
    )
    parser.add_argument(
        "--scenarios",
        type=Path,
        default=SCRIPT_DIR / "scenarios.jsonl",
        help="Scenarios JSONL file (or slice file in training/sim_gen/slices/)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "runtime" / "sim_batch",
        help="Directory for per-episode SQLite sessions and completion markers",
    )
    parser.add_argument(
        "--export-out",
        type=Path,
        default=None,
        help="Optional output JSONL path to auto-export validated records when done (e.g. training_data/batch_gemini.jsonl)",
    )
    parser.add_argument("--compact-ratio", type=float, default=0.80, help="Compact ratio for export_golem_logs")

    parser.add_argument("--repeats", type=int, default=1, help="Number of passes over scenarios with rotated card pairs")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for deterministic card pairing & export")
    parser.add_argument("--turns", type=int, default=12, help="Default dialogue turns per episode")
    parser.add_argument("--turns-override", type=int, default=None, help="Force exact turn count for all scenarios")
    parser.add_argument("--offset", type=int, default=0, help="Skip the first N scheduled episodes")
    parser.add_argument("--max-episodes", type=int, default=None, help="Run at most N episodes")
    parser.add_argument(
        "--start-at",
        default="",
        help="ISO-8601 UTC start timestamp for episodes (defaults to current UTC time)",
    )

    parser.add_argument("--workers", type=int, default=4, help="Parallel episode worker threads (default: 4)")
    parser.add_argument("--temperature", type=float, default=0.75, help="Teacher sampling temperature")
    parser.add_argument("--timeout", type=int, default=120, help="Per-request HTTP timeout in seconds")
    parser.add_argument("--max-retries", type=int, default=3, help="Max Golem validation retries per turn")
    parser.add_argument("--delay-seconds", type=float, default=0.0, help="Optional pacing delay before each API call")
    parser.add_argument("--json-mode", action="store_true", help="Send response_format=json_object when supported")
    parser.add_argument("--no-clean-partial", action="store_true", help="Do not delete incomplete DBs before retrying")
    parser.add_argument("--export-only", action="store_true", help="Skip generation and only export completed episodes")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned episode schedule without calling APIs")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    load_dotenv(args.dotenv)

    if args.export_only:
        export_path = args.export_out or (REPO_ROOT / "training_data" / f"batch_{args.provider}.jsonl")
        n_dbs, n_recs, n_rej = export_completed_sessions(
            args.out_dir,
            export_path,
            compact_ratio=args.compact_ratio,
            seed=args.seed,
        )
        print(
            f"[EXPORT] Scanned {n_dbs} completed DBs -> wrote {n_recs} validated records to {export_path} "
            f"({n_rej} rejected)"
        )
        return 0

    provider_name, api_base, api_key, model, use_json_mode = resolve_provider_settings(args)

    cards = sorted(args.cards_dir.glob("*.yaml"))
    if len(cards) < 2:
        print(f"[ERROR] Need at least 2 *.yaml cards in {args.cards_dir}", file=sys.stderr)
        return 1

    if not args.scenarios.is_file():
        print(f"[ERROR] Scenarios file not found: {args.scenarios}", file=sys.stderr)
        return 1
    scenarios = [
        json.loads(line)
        for line in args.scenarios.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    schedule = build_episode_schedule(
        cards,
        scenarios,
        repeats=args.repeats,
        seed=args.seed,
        default_turns=args.turns,
        turns_override=args.turns_override,
        offset=args.offset,
        max_episodes=args.max_episodes,
    )

    already_done = sum(1 for sp in schedule if (args.out_dir / sp.episode_id / "_complete.json").exists())
    remaining = len(schedule) - already_done
    est_turns = sum(sp.turns + (sp.turns // 6) * 2 + (1 if sp.scenario.get("world_stimulus") else 0) for sp in schedule)

    print("=" * 72)
    print("ICARUS — MULTI-TEACHER SIMULACRA BATCH RUNNER")
    print("=" * 72)
    print(f"Provider:         {provider_name} ({api_base})")
    print(f"Model:            {model}")
    print(f"Cards / Scen:     {len(cards)} cards x {len(scenarios)} scenarios (repeats={args.repeats})")
    print(f"Scheduled:        {len(schedule)} episodes ({already_done} already complete, {remaining} to run)")
    print(f"Est. Golem turns: ~{est_turns} resolved decisions")
    print(f"Workers:          {args.workers} | json_mode={use_json_mode} | temp={args.temperature}")
    print(f"Output Dir:       {args.out_dir}")
    if args.export_out:
        print(f"Auto-Export:      {args.export_out}")
    print("=" * 72)

    if args.dry_run:
        for idx, sp in enumerate(schedule[:15], 1):
            marker = "DONE" if (args.out_dir / sp.episode_id / "_complete.json").exists() else "TODO"
            print(
                f"  [{idx:03d}] [{marker}] {sp.episode_id} "
                f"(turns={sp.turns}, stimulus={'yes' if sp.scenario.get('world_stimulus') else 'no'})"
            )
        if len(schedule) > 15:
            print(f"  ... ({len(schedule) - 15} more episodes)")
        print("[DRY RUN] Schedule verified. No API calls made.")
        return 0

    if not api_key:
        env_name = args.api_key_env or PROVIDER_PRESETS[args.provider].api_key_env
        print(
            f"[ERROR] Missing API key for provider '{provider_name}'. "
            f"Set {env_name} in your environment or {args.dotenv}, or pass --api-key.",
            file=sys.stderr,
        )
        return 1

    gl = sim_arena.load_golem_loop(args.simulacra_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    extra_headers: Dict[str, str] = {}
    if provider_name == "openrouter":
        extra_headers["HTTP-Referer"] = "https://github.com/icarus-slm"
        extra_headers["X-Title"] = "Icarus Sim Batch Runner"

    lock = threading.Lock()
    counts = {"completed": 0, "skipped": 0, "failed": 0, "turns": 0}
    results: List[EpisodeResult] = []
    t_batch = time.monotonic()

    def _run_one(sp: EpisodeSpec) -> EpisodeResult:
        res = run_episode(
            gl,
            sp,
            args.out_dir,
            start_at=args.start_at,
            api_base=api_base,
            api_key=api_key,
            model=model,
            provider_name=provider_name,
            temperature=args.temperature,
            timeout=args.timeout,
            max_decision_retries=args.max_retries,
            use_json_mode=use_json_mode,
            delay_seconds=args.delay_seconds,
            clean_partial=not args.no_clean_partial,
            extra_headers=extra_headers or None,
        )
        with lock:
            counts[res.status] += 1
            counts["turns"] += res.turns_resolved
            done_total = counts["completed"] + counts["skipped"] + counts["failed"]
            if res.status == "failed":
                print(
                    f"[{done_total}/{len(schedule)}] FAIL {res.episode_id} "
                    f"({res.elapsed_sec:.1f}s): {res.error[:140]}",
                    flush=True,
                )
            elif res.status == "completed":
                print(
                    f"[{done_total}/{len(schedule)}] OK   {res.episode_id} "
                    f"({res.turns_resolved} turns, {res.elapsed_sec:.1f}s)",
                    flush=True,
                )
        return res

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_run_one, sp) for sp in schedule]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    total_elapsed = round(time.monotonic() - t_batch, 2)
    manifest = {
        "provider": provider_name,
        "api_base": api_base,
        "model": model,
        "scheduled": len(schedule),
        "completed": counts["completed"],
        "skipped": counts["skipped"],
        "failed": counts["failed"],
        "turns_resolved": counts["turns"],
        "elapsed_sec": total_elapsed,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "failed_episodes": [
            {"episode_id": r.episode_id, "error": r.error}
            for r in results
            if r.status == "failed"
        ],
    }
    manifest_path = args.out_dir / "batch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("-" * 72)
    print(
        f"[BATCH DONE] completed={counts['completed']} skipped={counts['skipped']} "
        f"failed={counts['failed']} turns={counts['turns']} elapsed={total_elapsed}s"
    )
    print(f"Manifest: {manifest_path}")

    if args.export_out:
        n_dbs, n_recs, n_rej = export_completed_sessions(
            args.out_dir,
            args.export_out,
            compact_ratio=args.compact_ratio,
            seed=args.seed,
        )
        print(
            f"[EXPORT] Scanned {n_dbs} completed DBs -> wrote {n_recs} validated records to {args.export_out} "
            f"({n_rej} rejected)"
        )

    return 0 if counts["failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
