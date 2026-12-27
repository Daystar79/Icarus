#!/usr/bin/env python3
"""Pluggable teacher backends for multi-day synthetic Simulacra life generation.

Supports:
- Local headless CLI teachers: agy-cli, codex-cli, vibe-cli, grok-cli
- OpenAI-compatible HTTP APIs: gemini, openai, grok, openrouter, local, lmstudio
- Deterministic mock backend for zero-cost dry runs and unit tests
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class ProviderPreset:
    name: str
    api_base: str
    api_key_env: str
    default_model: str
    fallback_key: str = ""
    supports_json_mode: bool = True


PROVIDER_PRESETS: Dict[str, ProviderPreset] = {
    "agy-cli": ProviderPreset(
        name="agy-cli",
        api_base="cli://agy",
        api_key_env="AGY_CLI_UNUSED",
        default_model="agy-cli",
        fallback_key="cli",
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
    "vibe-cli": ProviderPreset(
        name="vibe-cli",
        api_base="cli://vibe",
        api_key_env="VIBE_CLI_UNUSED",
        default_model="vibe-cli",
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
    "mock": ProviderPreset(
        name="mock",
        api_base="mock://local",
        api_key_env="MOCK_UNUSED",
        default_model="mock",
        fallback_key="mock",
        supports_json_mode=False,
    ),
}

RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}

LIFE_DECISION_SYSTEM_PROMPT = (
    "You are inhabiting a consenting adult character living a continuous multi-day life inside Simulacra. "
    "Always obey packet_tiers.must_respect even under context pressure. "
    "Read identity_anchor (including cultural_bias, depth_of_knowledge, history_anchors, physical), voice_contract, voice_guidance, voice_drift, body, emotions, maintenance_needs, "
    "pressing_needs, scene_time, current_goals, recalled_memories, decision_residue, reading, reading_shelf, "
    "relationship_state, body_echo, activity, behavior_context (including drives and opportunities), world (tools, observations, results), "
    "attention, initiative_result, and recent. "
    "Carry real continuity across days: use decision_residue for recent causal continuity and remember prior conversations, routines, promises, meals, and sleep. "
    "When reading or reading_shelf is present, ground any learning or memories about a book strictly in passages actually delivered in 'reading'. "
    "Never invent physiological numbers, never leak engine or hormone jargon (polyvagal, Z1-Z6, reactive/deliberative, "
    "constrained_deliberative, pressure_band, mask_strain, psychosomatic, salience, somatic_map, cortisol, adrenaline, dopamine, serotonin, oxytocin, vasopressin, "
    "endorphins, melatonin, endocrine, autonomic, ocular fatigue, sleep debt, social comfort), never use therapy/AI-assistant "
    "stock phrases, and never copy 8+ consecutive words from card fields (including cultural_bias, cognitive_bias, cognitive_gift, and voice). "
    "Let vocal changes show in how the words come out; avoid repeating 'her voice is/sounds...' stage labels across turns. "
    "Keep host_notes and recalled_memories private unless this character chooses to disclose them. "
    "Keep ordinary turns light and natural: do NOT fill optional fields unless something genuinely happens this turn. "
    "Required keys on EVERY turn: "
    "id (exact event.id), "
    "body_check ({ate: bool, slept: bool, sensation: 'none'|'felt'}). "
    "On incoming turns, emit presentation FIRST as an object with optional separate fields: "
    "does (one-line observable action, no asterisks), emotion (one-line visible feeling, no asterisks), "
    "tell (one-line bodily tell, no asterisks), and says (plain spoken words, NO asterisks, multi-paragraph \\n\\n allowed). "
    "Omit unused optional presentation fields — NEVER emit 'none', 'n/a', or 'null'. "
    "Silent beat-only incoming turns (does/emotion/tell with no says) are allowed. "
    "NEVER emit presentation (no does/emotion/tell/says) or reply on behavior_timer turns. "
    "Do NOT emit _think or [THINK] tags. "
    "Also emit when genuinely relevant: focus (exact ID from attention.available, 'activity:<id>' for a started activity, or null; omit to keep current), "
    "motivation_events ({id: {evidence, strength: 0..100, status: 'active'|'dormant'|'abandoned', reason}}), "
    "plans ([{id, at: ISO-8601-with-tz, context}]), dialect (short string or null to clear), and learning/notebook when reading. "
    "When world.tools offers a tool, select its branch with behavior.tool_call ({id, arguments}) and wait for the host result before reporting effects. "
    "When behavior_context.opportunities offers concrete steps, weigh benefit/cost/wait_cost; if choosing one, set behavior.opportunity (its ID) and optional behavior.expectation ({benefit, cost, wait_cost}). "
    "Use behavior_context.drives (boredom, curiosity) as context, not commands. "
    "Strict coupling rules: "
    "- All bodily fields inside experience.stimulus MUST be from the exact allowed set (food_intake, exertion, physical_pain, "
    "emotional_distress, cold_exposure, heat_exposure, noise_exposure, bright_light_exposure, threat_level, social_pressure, "
    "physical_pleasure, social_comfort, playful_stimulation, visceral_comfort, sexual_pleasure, sexual_arousal, "
    "tactile_contact, thermal_contact, musculoskeletal_soreness, ocular_fatigue, headache, somatic_map, emotions). "
    "Sexual activity moves both pleasure channels: report distinctly sexual enjoyment under sexual_pleasure and also as physical_pleasure, not one instead of the other. "
    "Numeric fields are plain integers 0..100 (thermal_contact is signed -100..100; NEVER strings or nested objects). "
    "Put any localized body-part sensation inside experience.stimulus.somatic_map as {region: {sensation_name: int_0_to_100}} "
    "using strictly SINGULAR valid regions (e.g. stomach, chest, throat, head, eye, neck, shoulder, upper_back, lower_back, "
    "hand, skin, whole_body, optionally prefixed with left_/right_ — NEVER plurals like shoulders/eyes/hands and NEVER 'back'), "
    "never as extra keys in experience.stimulus. "
    "- If body_check.sensation == 'felt', include experience.stimulus with at least one integer bodily field or somatic_map. "
    "- If body_check.ate == true, record experience.stimulus.food_intake as an integer 1..100 (e.g. 25 for a snack, 45 for a full meal; unless a completing meal activity applies it) and never set food_intake on activity.op == 'start'. "
    "- If body_check.slept == true (going to sleep now), start an activity with op='start', stable id (e.g. 'sleep-dayN'), kind='sleep', state='sleeping', and duration_seconds (e.g. 25200..28800) — unless another activity is currently active in request.activity, in which case first complete or interrupt the active activity before starting sleep (and set body_check.slept=false on that interrupt/complete turn). "
    "- Any activity MUST set op to one of 'start', 'complete', 'extend', 'interrupt', or 'resume', and state to ONLY one of 'awake', 'resting', or 'sleeping' (never 'working', 'reading', etc.). If request.activity is already present (an activity is currently active), NEVER emit activity.op == 'start'; you must first 'complete' or 'interrupt' the active activity (or omit 'activity'). When event.activity_due is present (a due activity event), you MUST emit activity with id == event.activity_due and op in ('complete', 'extend', 'interrupt') — NEVER omit activity or use a different id on a due activity event. NEVER emit activity.op == 'complete' unless event.activity_due is present (an activity can only be completed on or after its due event; to end an active activity early, use op='interrupt', or omit 'activity' to let it keep running). "
    "- If pressing_needs is non-empty on an idle turn, either address the need (e.g. eat/rest/sleep or start an addressing activity) OR include need_deferral as {\"need\": \"<pressing_need>\", \"reason\": \"<short non-empty reason>\"} (or a list of such objects if multiple needs are pressing, e.g. [{\"need\": \"hunger\", \"reason\": \"finishing this task before eating\"}]). "
    "- On behavior_timer turns (or when acting on behavior_context), use behavior ({choice: 'select'|'continue'|'interrupt'|'refuse'|'defer'|'withdraw'|'propose'|'inactive', optional branch/reason/recipient/message/discovery/request_choice}) and NEVER emit presentation or reply. "
    "- On EVERY incoming (social/conversational) turn and any emotionally charged event, include appraisal with 1-3 relevant integer scores 0..100 from (interest, attraction, disgust, unease, uncertainty); omit appraisal on purely neutral solo turns rather than emitting an empty {}. "
    "- Omit goal_events on ordinary turns. If emitted, goal_events MUST be a JSON object keyed by an existing goal ID, where each value is an object containing a non-empty 'evidence' string (describing the observed event or choice) and optional choice ('pursued'|'passed'|'prevented') or status ('active'|'blocked'|'dormant'|'completed'|'abandoned'). "
    "- Only emit remember (list of {id, kind: 'detailed'|'footnote'|'dream', summary, reason, cues}) for real milestones worth carrying into future days (~2-5% of turns); do not emit remember solely for immediate turn-to-turn continuity (decision_residue handles that automatically). "
    "- Only emit notebook when the character genuinely jots a personal note, and dream ({scene: str, optional fragment: str + cues: [1..8 short strings] together, optional mood: {\"<emotion>\": int_1_to_100} single-entry dict e.g. {\"unease\": 35}}) only when dream_opportunity is present. "
    "Do NOT call any tools or shell commands. Respond ONLY with a single valid JSON object."
)

BEAT_PROMPT_SYSTEM = (
    "You are a lightweight scene director for a continuous multi-day synthetic life simulation between consenting adults. "
    "Given the current day, time of day, phase, and recent history, write a short, natural, grounded message or world event "
    "(1-3 sentences, plain realistic everyday tone, no melodrama, no framework jargon). "
    "Return ONLY a JSON object with keys: {\"text\": \"...\", \"topic\": \"...\"}."
)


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


def parse_json_response(raw_content: str) -> Dict[str, Any]:
    """Extracts a JSON object from teacher output, preserving optional [THINK] as _think."""
    text = raw_content.strip()
    think_text: Optional[str] = None

    if text.startswith("[THINK]"):
        end_idx = text.find("[/THINK]")
        if end_idx != -1:
            think_text = text[len("[THINK]") : end_idx].strip()
            text = text[end_idx + len("[/THINK]") :].strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
        else:
            text = "\n".join(lines[1:]).strip()

    parsed_obj: Optional[Dict[str, Any]] = None
    try:
        candidate = json.loads(text)
        if isinstance(candidate, dict):
            parsed_obj = candidate
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidate = json.loads(text[start : end + 1])
            if isinstance(candidate, dict):
                parsed_obj = candidate

    if parsed_obj is None:
        raise ValueError(f"Teacher response did not contain a JSON object: {raw_content[:180]!r}")

    if think_text and "_think" not in parsed_obj:
        parsed_obj["_think"] = think_text
    return parsed_obj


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


class TeacherBackend:
    """Unified interface over CLI teachers, OpenAI-compatible APIs, and mock mode."""

    def __init__(
        self,
        provider: str,
        *,
        model: Optional[str] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.75,
        timeout: int = 180,
        max_http_retries: int = 5,
    ) -> None:
        if provider not in PROVIDER_PRESETS:
            raise ValueError(f"Unknown provider {provider!r}; expected one of {sorted(PROVIDER_PRESETS)}")
        self.preset = PROVIDER_PRESETS[provider]
        self.provider = provider
        self.model = model or self.preset.default_model
        self.api_base = api_base or self.preset.api_base
        self.api_key = api_key or os.environ.get(self.preset.api_key_env, "") or self.preset.fallback_key
        self.temperature = temperature
        self.timeout = timeout
        self.max_http_retries = max_http_retries

    def _call_cli(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        cli_name = self.api_base[len("cli://") :].strip()
        binary = _find_cli_binary(cli_name)

        if cli_name == "codex":
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            with tempfile.NamedTemporaryFile(prefix="icarus-life-codex-", suffix=".json", delete=False) as tf:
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
                if self.model and self.model != "codex-cli":
                    cmd.extend(["-m", self.model])
                cmd.append(full_prompt)
                res = subprocess.run(
                    cmd,
                    cwd=tempfile.gettempdir(),
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                )
                if res.returncode != 0:
                    raise RuntimeError(f"codex exec failed ({res.returncode}): {res.stderr[-500:]}")
                content = out_path.read_text(encoding="utf-8").strip()
                if not content:
                    raise ValueError("Empty output from codex exec")
                return parse_json_response(content)
            finally:
                out_path.unlink(missing_ok=True)

        if cli_name == "agy":
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            cmd = [
                binary,
                "--output-format",
                "text",
                "--disable-slash-commands",
                "--effort",
                "low",
                "--sandbox",
            ]
            if self.model and self.model != "agy-cli":
                cmd.extend(["--model", self.model])
            cmd.extend(["--print", full_prompt])
            res = subprocess.run(
                cmd,
                cwd=tempfile.gettempdir(),
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            if res.returncode != 0:
                raise RuntimeError(f"agy cli failed ({res.returncode}): {res.stderr[-500:]}")
            content = res.stdout.strip()
            if not content:
                raise ValueError("Empty output from agy cli")
            return parse_json_response(content)

        if cli_name == "vibe":
            with tempfile.NamedTemporaryFile(prefix="icarus-life-vibe-sys-", suffix=".txt", mode="w", encoding="utf-8", delete=False) as sf:
                sf.write(system_prompt + "\n")
                sys_path = Path(sf.name)
            with tempfile.NamedTemporaryFile(prefix="icarus-life-vibe-prompt-", suffix=".txt", mode="w", encoding="utf-8", delete=False) as pf:
                pf.write(user_prompt + "\n")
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
                    "--enabled-tools",
                    "__none__",
                    "--max-turns",
                    "4",
                ]
                if self.model and self.model != "vibe-cli":
                    cmd.extend(["--model", self.model])
                res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=self.timeout)
                if res.returncode != 0:
                    raise RuntimeError(f"vibe cli failed ({res.returncode}): {res.stderr[-500:]}")
                content = res.stdout.strip()
                if not content:
                    raise ValueError("Empty output from vibe cli")
                return parse_json_response(content)
            finally:
                sys_path.unlink(missing_ok=True)
                prompt_path.unlink(missing_ok=True)

        if cli_name == "grok":
            with tempfile.NamedTemporaryFile(prefix="icarus-life-grok-", suffix=".txt", mode="w", encoding="utf-8", delete=False) as pf:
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
                if self.model and self.model != "grok-cli":
                    cmd.extend(["-m", self.model])
                res = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=self.timeout)
                if res.returncode != 0:
                    raise RuntimeError(f"grok cli failed ({res.returncode}): {res.stderr[-500:]}")
                content = res.stdout.strip()
                if not content:
                    raise ValueError("Empty output from grok cli")
                return parse_json_response(content)
            finally:
                prompt_path.unlink(missing_ok=True)

        raise ValueError(f"Unsupported CLI teacher backend: {cli_name}")

    def _call_http(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.preset.supports_json_mode:
            payload["response_format"] = {"type": "json_object"}

        url = f"{self.api_base.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_err: Optional[Exception] = None
        for attempt in range(self.max_http_retries):
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                content = data["choices"][0]["message"]["content"]
                return parse_json_response(content)
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:400]
                last_err = RuntimeError(f"HTTP {exc.code}: {body}")
                if exc.code in RETRYABLE_HTTP_CODES and attempt + 1 < self.max_http_retries:
                    retry_after = exc.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else 2.0 * (2**attempt)
                    time.sleep(min(delay, 30.0))
                    continue
                raise last_err from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt + 1 < self.max_http_retries:
                    time.sleep(min(2.0 * (2**attempt), 30.0))
                    continue
                raise
        raise RuntimeError(f"Teacher HTTP call failed after retries: {last_err}")

    def _mock_decision(self, pending: Dict[str, Any], phase_hint: str = "") -> Dict[str, Any]:
        """Deterministic, Simulacra resolve()-valid decision for tests and dry runs."""
        event = pending.get("event") or {}
        event_id = event.get("id", "unknown")
        kind = event.get("kind", "incoming")
        trigger = event.get("trigger", "")
        char_id = pending.get("character_id") or (pending.get("identity_anchor") or {}).get("character_id") or "char"
        name = (pending.get("identity_anchor") or {}).get("call_name") or char_id
        context = str(event.get("text") or event.get("context") or "").strip()
        pressing = pending.get("pressing_needs") or []

        def _deferrals_for_pressing(exclude: set[str] | None = None) -> list[dict[str, str]]:
            skip = exclude or set()
            items: list[dict[str, str]] = []
            for entry in pressing:
                need = entry.get("need") if isinstance(entry, dict) else str(entry)
                if need and need not in skip:
                    items.append({"need": str(need), "reason": "Finishing the current routine first."})
            return items

        decision: Dict[str, Any] = {
            "id": event_id,
            "character_id": char_id,
            "body_check": {"ate": False, "slept": False, "sensation": "none"},
            "_think": f"Staying grounded as {name} during {phase_hint or kind}; keeping the turn proportional.",
        }

        if event.get("activity_due"):
            due_id = str(event["activity_due"])
            decision["activity"] = {"op": "complete", "id": due_id}
            decision["action"] = f"{name} wraps up the scheduled activity and checks in with the room."
            return decision

        if trigger == "behavior_timer":
            decision["behavior"] = {"choice": "inactive", "reason": "Keeping a steady pace for now."}
            decision["action"] = f"{name} takes a quiet moment before deciding what to do next."
            deferrals = _deferrals_for_pressing()
            if kind == "idle" and deferrals:
                decision["need_deferral"] = deferrals
            return decision

        if phase_hint == "sleep":
            decision["body_check"] = {"ate": False, "slept": True, "sensation": "none"}
            decision["activity"] = {
                "op": "start",
                "id": f"sleep-{event_id}",
                "kind": "sleep",
                "state": "sleeping",
                "duration_seconds": 27000,
                "summary": "Turning in for the night.",
            }
            decision["action"] = f"{name} switches off the lamp and settles in for sleep."
            if kind == "incoming":
                decision["reply"] = "Calling it a night here. Catch you in the morning."
            elif kind == "idle":
                deferrals = _deferrals_for_pressing({"sleep_debt", "fatigue"})
                if deferrals:
                    decision["need_deferral"] = deferrals
            return decision

        if phase_hint == "meal":
            decision["body_check"] = {"ate": True, "slept": False, "sensation": "felt"}
            decision["experience"] = {
                "stimulus": {"food_intake": 35, "visceral_comfort": 22},
            }
            decision["action"] = f"{name} takes a slow break to eat a hot meal."
            if kind == "incoming":
                decision["reply"] = "Just sat down with something warm to eat—needed the break."
            elif kind == "idle":
                deferrals = _deferrals_for_pressing({"hunger"})
                if deferrals:
                    decision["need_deferral"] = deferrals
            return decision

        if pending.get("dream_opportunity"):
            decision["dream"] = {
                "scene": "A quiet hallway with rain tapping against the glass and an open notebook on a desk.",
                "fragment": "Rain against the window and an unfinished page.",
                "cues": ["rain", "open notebook", "morning"],
            }

        if phase_hint == "milestone" and kind == "incoming":
            decision["remember"] = [
                {
                    "id": f"mem:{event_id}",
                    "kind": "detailed",
                    "summary": f"Shared a candid check-in about {event.get('topic') or 'the week ahead'}.",
                    "reason": "Worth carrying into the rest of the week",
                    "cues": [event.get("topic") or "week ahead", "check-in", "trust"],
                }
            ]

        if kind == "incoming":
            decision["action"] = f"{name} pauses for a beat, listening before answering."
            decision["appraisal"] = {"interest": 55}
            snippet = context[:70].rstrip(".!?") if context else "the day so far"
            decision["reply"] = (
                f"*{name} nods once, taking it in.*\n\n"
                f"Heard you on {snippet}. Let's take it one step at a time and see how the rest of the day shakes out."
            )
        elif kind == "world":
            decision["action"] = f"{name} takes stock of the shift in the room and adjusts course."
        else:
            decision["action"] = f"{name} checks the clock and stays steady with the current routine."
            deferrals = _deferrals_for_pressing()
            if deferrals:
                decision["need_deferral"] = deferrals

        return decision

    def decide_turn(
        self,
        pending: Dict[str, Any],
        *,
        phase_hint: str = "",
        day_index: int = 1,
        retry_feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.provider == "mock":
            return self._mock_decision(pending, phase_hint=phase_hint)

        event = pending.get("event") or {}
        activity_due = event.get("activity_due")
        if activity_due:
            meta_note = (
                f"Simulation context: Day {day_index}, phase=activity_due. "
                f"IMPORTANT: event.activity_due is '{activity_due}' (while event.id is '{event.get('id', '')}'). "
                f"You MUST include activity={{\"op\": \"complete\"|\"extend\"|\"interrupt\", \"id\": \"{activity_due}\"}} "
                "(include duration_seconds if op=='extend'; do NOT omit activity, do NOT start a new activity, "
                f"and use activity.id='{activity_due}', NOT event.id)."
            )
        else:
            meta_note = f"Simulation context: Day {day_index}, phase={phase_hint or 'routine'}."
            if phase_hint == "behavior_timer" or str(event.get("what_this_turn_is") or "").startswith("This is your own time"):
                meta_note += (
                    " IMPORTANT: This is an autonomous behavior_timer turn (your own time, no one new arrived). "
                    "Do NOT emit 'presentation' (no does/emotion/tell/says) and do NOT emit 'reply'. "
                    "Instead emit 'behavior' (e.g. {\"choice\": \"select\", ...} or {\"choice\": \"inactive\"}) "
                    "and optional private 'action'/'outcome' (or 'activity'/'need_deferral'). "
                    "To send an autonomous message, use behavior with branch='contact' (never reply/presentation)."
                )
            elif phase_hint == "sleep":
                meta_note += " It is bedtime; if the character is ready to sleep, set body_check.slept=true and start a sleeping activity (duration_seconds 25200..28800)."
            elif phase_hint == "meal":
                meta_note += " A meal is available; if the character eats, set body_check.ate=true and record experience.stimulus.food_intake as an integer 1..100 (e.g. 35), NOT a string or object."
            elif phase_hint == "milestone":
                meta_note += " If something genuinely meaningful lands in this conversation, you may record a concise remember entry."

            active_act = pending.get("activity")
            if active_act:
                act_id = active_act.get("id", "") if isinstance(active_act, dict) else ""
                meta_note += (
                    f" IMPORTANT: An activity ({act_id or 'current'}) is already active and is NOT due yet "
                    "(event.activity_due is absent). Do NOT emit activity.op='complete', 'extend', or 'start'. "
                    "Either omit 'activity' to let it continue, or emit activity={\"op\": \"interrupt\", "
                    f"\"id\": \"{act_id}\"}} to stop it early."
                )

            pressing = pending.get("pressing_needs") or []
            if (event.get("kind") == "idle" or phase_hint == "behavior_timer") and pressing:
                need_names = [
                    str(n.get("need") if isinstance(n, dict) else n)
                    for n in pressing
                ]
                meta_note += (
                    f" IMPORTANT: Pressing need(s) on this idle turn: {', '.join(need_names)}. "
                    "Either address them (e.g. eat with experience.stimulus.food_intake + body_check.ate=true, "
                    "rest/sleep, or start an addressing activity) OR include "
                    "\"need_deferral\": [{\"need\": \"<name>\", \"reason\": \"<short non-empty reason>\"}] "
                    "covering each pressing need."
                )

        user_prompt = f"{meta_note}\n\nPending request JSON:\n{json.dumps(pending, ensure_ascii=False)}"
        if retry_feedback:
            extra = ""
            rf_low = retry_feedback.lower()
            if activity_due:
                extra = (
                    f" Remember: this is a due activity event; include "
                    f"\"activity\": {{\"op\": \"complete\", \"id\": \"{activity_due}\"}} "
                    "(or op=\"extend\" with duration_seconds, or op=\"interrupt\") with exact "
                    f"activity.id=\"{activity_due}\" (NOT event.id)."
                )
            elif "focus id" in rf_low:
                avail = (pending.get("attention") or {}).get("available") or []
                avail_ids = [str(item.get("id")) for item in avail if isinstance(item, dict) and item.get("id")]
                extra = (
                    " Remember: omit 'focus' to keep your current focus, or set 'focus' to null, "
                    "or use 'activity:<started_activity_id>' (with the 'activity:' prefix), "
                    f"or one of these exact IDs: {avail_ids}."
                )
            elif "completed only after its due event" in rf_low or "extend requires status due" in rf_low:
                extra = (
                    " This is NOT a due activity event — omit the \"activity\" key entirely "
                    "(or use op=\"interrupt\" if stopping early). NEVER use op=\"complete\" or op=\"extend\" here."
                )
            elif "pressing need" in rf_low:
                extra = (
                    " Add \"need_deferral\": {\"need\": \"hunger\", \"reason\": \"short reason\"} "
                    "(use the exact pressing need name(s) listed in the error, or a list of objects for multiple needs) "
                    "OR directly address the need."
                )
            elif "effects apply at completion" in rf_low:
                extra = (
                    " Do NOT include \"food_intake\" inside top-level \"experience\" or "
                    "\"experience.stimulus\" on the same turn as \"activity\": {\"op\": \"start\", ...}. "
                    "Simplest valid fix: OMIT the \"activity\" key entirely on this turn, keep "
                    "\"experience\": {\"stimulus\": {\"food_intake\": 35}}, and set \"body_check\": "
                    "{\"ate\": true, \"slept\": false, \"sensation\": \"felt\"}."
                )
            elif "extra data:" in rf_low:
                extra = (
                    " Your output contained extra text or a second JSON object after the first JSON object. "
                    "Return EXACTLY ONE JSON object and nothing else."
                )
            user_prompt += (
                f"\n\nYour previous JSON decision was rejected by Simulacra: {retry_feedback}.{extra} "
                "Fix the exact issue and return ONLY a single valid JSON object matching event.id."
            )

        if self.api_base.startswith("cli://"):
            return self._call_cli(LIFE_DECISION_SYSTEM_PROMPT, user_prompt)
        return self._call_http(LIFE_DECISION_SYSTEM_PROMPT, user_prompt)

    def generate_beat_prompt(
        self,
        *,
        speaker_name: str,
        listener_name: str,
        day_index: int,
        phase: str,
        scene_time_str: str,
        seed_hint: str,
        recent_summary: str,
    ) -> Dict[str, str]:
        """Generates a grounded opener/world beat for a day phase."""
        if self.provider == "mock":
            return {
                "text": f"Day {day_index} ({phase}): {seed_hint}",
                "topic": f"day{day_index}_{phase}",
            }

        user_prompt = json.dumps(
            {
                "speaker": speaker_name,
                "listener": listener_name,
                "day": day_index,
                "phase": phase,
                "time": scene_time_str,
                "seed_hint": seed_hint,
                "recent_summary": recent_summary[-1200:],
            },
            ensure_ascii=False,
        )
        if self.api_base.startswith("cli://"):
            out = self._call_cli(BEAT_PROMPT_SYSTEM, user_prompt)
        else:
            out = self._call_http(BEAT_PROMPT_SYSTEM, user_prompt)
        return {
            "text": str(out.get("text") or seed_hint).strip(),
            "topic": str(out.get("topic") or f"day{day_index}_{phase}").strip(),
        }
