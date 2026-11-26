"""Prompt assembly, request compaction, and decision JSON parsing for Golem."""

from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Optional, Tuple

SYSTEM_PROMPT_COMPACT = (
    "You are the Simulacra cognitive decision engine inside the Golem loop. "
    "Read identity_anchor, tick, maintenance_needs, and recent context. "
    "Never invent physiological numbers. Output a single valid golem_loop.resolve() JSON object "
    "matching event.id (with optional leading [THINK]...[/THINK] reasoning)."
)

SYSTEM_PROMPT_FULL = (
    "You are the Simulacra cognitive decision engine inside the Golem loop. "
    "Start from identity_anchor (voice, hard_bans, conversational_stance, cognitive_bias, cognitive_gift). "
    "Use tick.psychosomatic_snapshot and maintenance_needs as ground truth—never invent bodily numbers. "
    "Keep host_notes and recalled_memories private unless this character has reason to disclose them. "
    "Obey behavior_guidance and reply_guidance. Output a single valid golem_loop.resolve() JSON object "
    "matching event.id (with optional leading [THINK]...[/THINK] reasoning)."
)

STATIC_GUIDANCE_KEYS = (
    "identity_first_rule",
    "enforcement_rules",
    "body_pressure_is_not_an_action_order",
    "avoid_automatic_echo_or_repetition",
)

ALLOWED_DECISION_KEYS = {
    "id",
    "character_id",
    "action",
    "outcome",
    "reply",
    "appraisal",
    "experience",
    "activity",
    "goal_events",
    "plans",
    "learning",
}

VALID_APPRAISAL_KEYS = {"interest", "attraction", "disgust", "unease", "uncertainty"}
VALID_ACTIVITY_OPS = {"start", "complete", "extend", "interrupt", "resume"}

FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def compact_request(req: Dict[str, Any]) -> Dict[str, Any]:
    """Strips static guidance boilerplate for faster SLM/mobile prefill while keeping live state."""
    out = copy.deepcopy(req)
    out.pop("reply_guidance", None)
    bg = out.get("behavior_guidance")
    if isinstance(bg, dict):
        for key in STATIC_GUIDANCE_KEYS:
            bg.pop(key, None)
        if not bg:
            out.pop("behavior_guidance", None)
    return out


def extract_event_id(payload: Dict[str, Any]) -> str:
    """Extracts event.id from either a standard/compact request or a split_cache payload."""
    if "dynamic_turn" in payload and isinstance(payload["dynamic_turn"], dict):
        event = payload["dynamic_turn"].get("event", {})
        if isinstance(event, dict) and isinstance(event.get("id"), str):
            return event["id"]
    event = payload.get("event", {})
    if isinstance(event, dict) and isinstance(event.get("id"), str):
        return event["id"]
    raise ValueError("Pending payload does not contain a string event.id")


def build_messages(
    payload: Dict[str, Any],
    *,
    compact: bool = True,
) -> List[Dict[str, str]]:
    """Builds chat messages for the SLM from a Golem pending request or split_cache payload."""
    if "static_prefix" in payload and "dynamic_turn" in payload:
        system_content = (
            f"{SYSTEM_PROMPT_COMPACT if compact else SYSTEM_PROMPT_FULL}\n\n"
            f"{json.dumps(payload['static_prefix'], ensure_ascii=False)}"
        )
        dynamic = compact_request(payload["dynamic_turn"]) if compact else payload["dynamic_turn"]
        user_content = json.dumps(dynamic, ensure_ascii=False)
        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]

    body = compact_request(payload) if compact else payload
    system_content = SYSTEM_PROMPT_COMPACT if compact else SYSTEM_PROMPT_FULL
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": json.dumps(body, ensure_ascii=False)},
    ]


def split_think_and_body(raw_text: str) -> Tuple[Optional[str], str, List[str]]:
    """Extracts optional leading [THINK]...[/THINK] reasoning before the decision JSON."""
    issues: List[str] = []
    stripped = raw_text.strip()
    if stripped.startswith("[THINK]"):
        end_idx = stripped.find("[/THINK]")
        if end_idx == -1:
            return None, stripped, ["Unclosed [THINK] block"]
        think = stripped[len("[THINK]") : end_idx].strip()
        body = stripped[end_idx + len("[/THINK]") :].strip()
        return think, body, issues
    return None, stripped, issues


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = FENCE_RE.search(text)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def parse_decision(
    raw_text: str,
    expected_event_id: str,
    *,
    character_id: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], List[str]]:
    """Parses and validates an SLM output into a golem_loop.resolve() decision dict."""
    think, body, issues = split_think_and_body(raw_text)
    obj = _extract_json_object(body)
    if obj is None:
        issues.append("Output does not contain a valid JSON object")
        return None, think, issues

    # Allow teacher models that put private reasoning in `_think`
    if "_think" in obj:
        inline_think = obj.pop("_think")
        if isinstance(inline_think, str) and not think:
            think = inline_think

    if obj.get("id") != expected_event_id:
        issues.append(f"Decision id {obj.get('id')!r} does not match expected {expected_event_id!r}")

    unknown = sorted(set(obj.keys()) - ALLOWED_DECISION_KEYS)
    if unknown:
        issues.append(f"Unexpected decision keys: {', '.join(unknown)}")

    appraisal = obj.get("appraisal")
    if appraisal is not None:
        if not isinstance(appraisal, dict):
            issues.append("appraisal must be an object")
        else:
            for key, val in appraisal.items():
                if key not in VALID_APPRAISAL_KEYS:
                    issues.append(f"Invalid appraisal key: {key}")
                elif not isinstance(val, (int, float)) or not (0 <= val <= 100):
                    issues.append(f"Appraisal {key} out of range 0..100: {val!r}")

    activity = obj.get("activity")
    if activity is not None:
        if not isinstance(activity, dict):
            issues.append("activity must be an object")
        elif activity.get("op") not in VALID_ACTIVITY_OPS:
            issues.append(f"Invalid activity.op: {activity.get('op')!r}")

    if character_id and "character_id" not in obj:
        obj["character_id"] = character_id

    return (obj if not issues else None), think, issues
