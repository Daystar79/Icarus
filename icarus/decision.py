"""Prompt assembly, request compaction, and decision JSON parsing for Simulacra."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .contract import (
    ALLOWED_DECISION_KEYS,
    BODY_STIMULUS_FIELDS,
    REGION_ZONE,
    SYSTEM_TERMS,
    TELEMETRY_BLEED_TERMS,
    VALID_ACTIVITY_OPS,
    VALID_APPRAISAL_KEYS,
    VALID_BEHAVIOR_CHOICES,
    VALID_GOAL_CHOICES,
    VALID_GOAL_FIELDS,
    VALID_GOAL_STATUSES,
    VALID_MOTIVATION_FIELDS,
    VALID_MOTIVATION_STATUSES,
    VALID_PRESSING_NEEDS,
    VALID_REMEMBER_KINDS,
    is_valid_somatic_location,
)

SYSTEM_PROMPT_COMPACT = (
    "You are the Simulacra cognitive decision engine. "
    "Always obey packet_tiers.must_respect even under context pressure. "
    "Read identity_anchor, voice_contract, voice_guidance, body, emotions, maintenance_needs, "
    "pressing_needs, scene_time, decision_residue, reading, reading_shelf, behavior_context, and recent context. "
    "In constrained deliberation (constrained_deliberative / voice_guidance.active_mode == 'constrained'), keep choosing without calm concession, stay under the constrained word cap, and use at most 2 marked opening lines. "
    "Never invent physiological numbers or leak engine/hormone jargon. Output a single valid Simulacra resolve() JSON object "
    "(with optional leading [THINK]...[/THINK] reasoning) containing: "
    'required "id" matching event.id; required "body_check" ({"ate": bool, "slept": bool, "sensation": "none"|"felt"}); '
    '"action" (brief physical beat); '
    '"reply" (in-character dialogue/prose with optional separate *...* opening lines before dialogue; required for incoming events, forbidden on behavior_timer turns); '
    'and optional "appraisal" (0..100 for interest/attraction/disgust/unease/uncertainty), '
    '"outcome", "experience", "activity", "behavior", "need_deferral", "goal_events", "motivation_events", "plans", '
    '"learning", "remember", "dialect", "dream", "notebook".'
)

SYSTEM_PROMPT_FULL = (
    "You are the Simulacra cognitive decision engine. "
    "Always obey packet_tiers.must_respect even under context pressure. "
    "Start from identity_anchor (voice, hard_bans, conversational_stance, cognitive_bias, cognitive_gift) and voice_contract. "
    "Use body, emotions, tick.psychosomatic_snapshot, maintenance_needs, pressing_needs, body_echo, decision_residue, reading, reading_shelf, and behavior_context as ground truth—never invent bodily numbers. "
    "Keep host_notes and recalled_memories private unless this character has reason to disclose them. "
    "Obey voice_guidance (including constrained deliberation caps and non-concession), behavior_guidance, goal_guidance, and reply_guidance. Output a single valid Simulacra resolve() JSON object "
    "(with optional leading [THINK]...[/THINK] reasoning) containing: "
    'required "id" matching event.id; required "body_check" ({"ate": bool, "slept": bool, "sensation": "none"|"felt"}); '
    '"action" (brief physical beat); '
    '"reply" (in-character dialogue/prose with optional separate *...* opening lines before dialogue; required for incoming events, forbidden on behavior_timer turns); '
    'and optional "appraisal" (0..100 for interest/attraction/disgust/unease/uncertainty), '
    '"outcome", "experience", "activity", "behavior", "need_deferral", "goal_events", "motivation_events", "plans", '
    '"learning", "remember", "dialect", "dream", "notebook".'
)

STATIC_GUIDANCE_KEYS = (
    "identity_first_rule",
    "enforcement_rules",
    "body_pressure_is_not_an_action_order",
    "avoid_automatic_echo_or_repetition",
)

FORBIDDEN_CONTROL_TOKENS = (
    "[INST]",
    "[/INST]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "<s>",
    "</s>",
    "<think>",
    "</think>",
)

BANNED_PROSE_JARGON = (
    r"\bpolyvagal\b",
    r"\bZ[1-6]\b",
    r"\bsomatic zone",
    r"\breactive regime\b",
    r"\bdeliberative regime\b",
    r"\bcognitive_regime\b",
    r"\bconstrained_deliberative\b",
    r"\bconstrained deliberative\b",
    r"\bpressure_band\b",
    r"\bpressure band\b",
    r"\bcognitive bias\b",
    r"\barbitration_status\b",
    r"\bbypassed_reactive\b",
    r"\bmask_strain\b",
    r"\bmask strain\b",
    r"\bmask_fracture\b",
    r"\binner split\b",
    r"\bsubconscious_visceral_truth\b",
    r"\bconscious_rationalization\b",
    r"\bpolyvagal_mode\b",
    r"\bDEFENSIVE_ACTIVE\b",
    r"\bGENERATIVE_ACTIVE\b",
    r"\bventral_grounded\b",
    r"\bsympathetic_mobilized\b",
    r"\bdorsal_freeze\b",
    r"\bdissociated_tunnel\b",
    r"\barbitrated\b",
    r"\bautonomic_surge\b",
    r"\binternal_friction\b",
    r"\bsalience\b",
    r"\bsomatic_map\b",
    r"\bpriority_arbitration\b",
    r"\bsensory_tunneling\b",
    r"\bdefense_posture\b",
    r"\brelational_momentum\b",
    r"\bpsychosomatic\b",
)
_BANNED_PROSE_JARGON_RE = [re.compile(pat, re.IGNORECASE) for pat in BANNED_PROSE_JARGON]

# Mirrors Simulacra scripts/golem_loop_modules/lifecycle.py character_consistency_violation().
CONCESSION_PATTERNS = (
    r"\byou(?:'re| are) right\b",
    r"\bi was wrong\b",
    r"\bfair enough\b",
    r"\bi concede\b",
    r"\byou convinced me\b",
    r"\bi see your point\b",
    r"\bthat makes sense\b",
    r"\bi'?ll do what you (?:say|want)\b",
    r"\bi'?ll go along with (?:it|you|that)\b",
    r"\bi'?ll change my mind\b",
)
_CONCESSION_RE = [re.compile(pat, re.IGNORECASE) for pat in CONCESSION_PATTERNS]

EMOTION_ASSERTIONS = {
    "joy": (
        re.compile(r"\bi(?:'m| am) (?:overjoyed|ecstatic|delighted|thrilled|over the moon)\b", re.IGNORECASE),
        re.compile(r"\bwhat a (?:joy|great day|wonderful surprise)\b", re.IGNORECASE),
    ),
    "sadness": (
        re.compile(r"\bi(?:'m| am) (?:devastated|heartbroken|crushed|gutted)\b", re.IGNORECASE),
    ),
}
OPPOSING_EMOTIONS = {("joy", "sadness"), ("joy", "alarm"), ("joy", "fear")}
REACTIVE_STRESS = 40

FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def compact_request(req: Dict[str, Any]) -> Dict[str, Any]:
    """Strips static guidance boilerplate for faster SLM/mobile prefill while keeping live state."""
    # Only the outer mapping and behavior_guidance are changed below. A deep
    # copy needlessly walks and reallocates the entire (often large) live state
    # tree on every mobile turn.
    out = dict(req)
    out.pop("reply_guidance", None)
    bg = out.get("behavior_guidance")
    if isinstance(bg, dict):
        bg = dict(bg)
        for key in STATIC_GUIDANCE_KEYS:
            bg.pop(key, None)
        out["behavior_guidance"] = bg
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


def extract_event_kind(payload: Dict[str, Any]) -> Optional[str]:
    """Extracts event.kind from either a standard/compact request or a split_cache payload."""
    if "dynamic_turn" in payload and isinstance(payload["dynamic_turn"], dict):
        event = payload["dynamic_turn"].get("event", {})
        if isinstance(event, dict) and isinstance(event.get("kind"), str):
            return event["kind"]
    event = payload.get("event", {})
    if isinstance(event, dict) and isinstance(event.get("kind"), str):
        return event["kind"]
    return None


def extract_identity_anchor(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Extracts identity_anchor from either a standard/compact request or a split_cache payload."""
    if "static_prefix" in payload and isinstance(payload["static_prefix"], dict):
        anchor = payload["static_prefix"].get("identity_anchor")
        if isinstance(anchor, dict):
            return anchor
    anchor = payload.get("identity_anchor")
    return anchor if isinstance(anchor, dict) else None


def extract_recent_replies(payload: Dict[str, Any], *, limit: int = 6) -> List[str]:
    """Extracts recent resolved character replies from a standard or split_cache payload."""
    recent = None
    if "dynamic_turn" in payload and isinstance(payload["dynamic_turn"], dict):
        recent = payload["dynamic_turn"].get("recent")
    if recent is None:
        recent = payload.get("recent")
    if not isinstance(recent, list):
        return []
    replies: List[str] = []
    for item in recent:
        if isinstance(item, dict):
            rep = item.get("reply")
            if isinstance(rep, str) and rep.strip():
                replies.append(rep.strip())
    return replies[-limit:] if limit > 0 else replies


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
    """Extracts optional leading [THINK]...[/THINK] or <think>...</think> reasoning before the decision JSON."""
    issues: List[str] = []
    stripped = raw_text.strip()
    for open_tag, close_tag in (("[THINK]", "[/THINK]"), ("<think>", "</think>")):
        if stripped.startswith(open_tag):
            end_idx = stripped.find(close_tag)
            if end_idx == -1:
                return None, stripped, [f"Unclosed {open_tag} block"]
            think = stripped[len(open_tag) : end_idx].strip()
            body = stripped[end_idx + len(close_tag) :].strip()
            if open_tag in think:
                issues.append(f"Nested {open_tag} tag inside leading {open_tag} block")
            if open_tag in body or close_tag in body:
                issues.append(f"Extra {open_tag} tag outside leading block")
            return think, body, issues
    if "[THINK]" in stripped or "[/THINK]" in stripped:
        issues.append("[THINK] tag must appear only at the start of the turn")
    return None, stripped, issues


def check_forbidden_tokens(text: str, label: str = "output") -> List[str]:
    """Detects forbidden control tokens that must never appear in assistant output."""
    issues: List[str] = []
    for tok in FORBIDDEN_CONTROL_TOKENS:
        if tok in text:
            issues.append(f"Forbidden control token {tok} in {label}")
    return issues


def check_reply_jargon(reply: str) -> List[str]:
    """Detects leaked Simulacra engine/hormone jargon in rendered reply text."""
    issues: List[str] = []
    for pattern in _BANNED_PROSE_JARGON_RE:
        match = pattern.search(reply)
        if match:
            issues.append(f"Jargon leak in reply: {match.group(0)!r}")
    lowered = reply.lower()
    for term in TELEMETRY_BLEED_TERMS:
        if re.search(r"\b" + re.escape(term) + r"\b", lowered):
            msg = f"Jargon leak in reply: {term!r}"
            if msg not in issues:
                issues.append(msg)
    return issues


def check_copied_anchor_words(identity_anchor: Dict[str, Any], reply: str) -> Optional[str]:
    """Mirrors golem_loop.copied_card_field: flags 8+ consecutive words copied from card fields."""
    reply_words = re.findall(r"[a-z0-9']+", reply.lower())
    if len(reply_words) < 8:
        return None
    reply_ngrams = {" ".join(reply_words[i : i + 8]) for i in range(len(reply_words) - 7)}

    candidates: List[Tuple[str, str]] = []
    for key in ("cognitive_bias", "cognitive_gift"):
        val = identity_anchor.get(key)
        if isinstance(val, str):
            candidates.append((key, val))
    voice = identity_anchor.get("voice")
    if isinstance(voice, dict):
        for k, v in voice.items():
            if isinstance(v, str):
                candidates.append((f"voice.{k}", v))

    for field_name, text in candidates:
        words = re.findall(r"[a-z0-9']+", text.lower())
        if len(words) < 8:
            continue
        for i in range(len(words) - 7):
            if " ".join(words[i : i + 8]) in reply_ngrams:
                return field_name
    return None


def extract_body_and_affect(payload: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Extracts (autonomic_body, emotions_map) from decision_context, split_cache, or full request."""
    source = payload.get("dynamic_turn") if isinstance(payload.get("dynamic_turn"), dict) else payload
    body: Dict[str, Any] = {}
    emotions: Dict[str, Any] = {}

    tick = source.get("tick")
    if isinstance(tick, dict) and isinstance(tick.get("psychosomatic_snapshot"), dict):
        snap = tick["psychosomatic_snapshot"]
        if isinstance(snap.get("autonomic_state"), dict):
            body = snap["autonomic_state"]
        affect = snap.get("affective_state")
        if isinstance(affect, dict):
            if isinstance(affect.get("emotions"), dict) and affect["emotions"]:
                emotions = affect["emotions"]
            elif isinstance(affect.get("primary_emotion"), str):
                emotions = {affect["primary_emotion"]: affect.get("emotional_intensity", 0)}
        return body, emotions

    if isinstance(source.get("body"), dict):
        body = source["body"]
    if isinstance(source.get("emotions"), dict):
        emotions = source["emotions"]
    return body, emotions


def check_character_consistency(payload: Dict[str, Any], reply: str) -> Optional[str]:
    """Mirrors golem_loop.character_consistency_violation() across all request payload shapes.

    Returns one of 'off_page_matrix', 'reactive_anti_concession', 'emotion_contradiction', or None.
    """
    lowered = reply.casefold()
    for term in SYSTEM_TERMS:
        if term in lowered:
            return "off_page_matrix"

    body, emotions = extract_body_and_affect(payload)
    stress = body.get("stress", 0) or 0
    arousal = body.get("arousal", 0) or 0
    reactive = (
        body.get("cognitive_regime") in ("reactive", "constrained_deliberative")
        or body.get("pressure_band") in ("constrained", "reactive")
        or bool(body.get("autonomic_surge"))
        or (isinstance(stress, (int, float)) and stress >= REACTIVE_STRESS)
        or (isinstance(arousal, (int, float)) and arousal >= REACTIVE_STRESS)
    )
    if reactive:
        for pattern in _CONCESSION_RE:
            if pattern.search(lowered):
                return "reactive_anti_concession"

    numeric_emotions = {
        k: v for k, v in emotions.items() if isinstance(k, str) and isinstance(v, (int, float))
    }
    if numeric_emotions:
        dominant, intensity = max(numeric_emotions.items(), key=lambda item: item[1])
        if intensity >= 70 and dominant in EMOTION_ASSERTIONS:
            for other, patterns in EMOTION_ASSERTIONS.items():
                if (dominant, other) in OPPOSING_EMOTIONS or (other, dominant) in OPPOSING_EMOTIONS:
                    for pattern in patterns:
                        if pattern.search(lowered):
                            return "emotion_contradiction"
    return None


def check_repeated_reply_phrase(
    recent_replies: List[str],
    reply: str,
    *,
    min_words: int = 7,
) -> Optional[str]:
    """Flags when `reply` recycles a `min_words`+ consecutive phrase from recent turns."""
    reply_words = re.findall(r"[a-z0-9']+", reply.lower())
    if len(reply_words) < min_words:
        return None
    reply_ngrams = {
        " ".join(reply_words[i : i + min_words])
        for i in range(len(reply_words) - min_words + 1)
    }
    for prev in recent_replies:
        prev_words = re.findall(r"[a-z0-9']+", prev.lower())
        if len(prev_words) < min_words:
            continue
        for i in range(len(prev_words) - min_words + 1):
            phrase = " ".join(prev_words[i : i + min_words])
            if phrase in reply_ngrams:
                return phrase
    return None


def check_repeated_reply_opener(
    recent_replies: List[str], reply: str
) -> Optional[str]:
    """Detects a leading *...* stage-beat opener copied verbatim from recent replies."""
    match = re.match(r"^\s*(\*[^*\n]{3,160}\*)", reply)
    if not match:
        return None
    opener = match.group(1).strip()
    opener_norm = " ".join(opener.lower().split())
    for prev in recent_replies:
        prev_match = re.match(r"^\s*(\*[^*\n]{3,160}\*)", prev)
        if prev_match and " ".join(prev_match.group(1).strip().lower().split()) == opener_norm:
            return opener
    return None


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
    identity_anchor: Optional[Dict[str, Any]] = None,
    recent_replies: Optional[List[str]] = None,
    request_payload: Optional[Dict[str, Any]] = None,
    require_reply: bool = False,
    require_body_check: bool = False,
    check_jargon: bool = True,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], List[str]]:
    """Parses and validates an SLM output into a Simulacra resolve() decision dict."""
    think, body, issues = split_think_and_body(raw_text)
    issues.extend(check_forbidden_tokens(raw_text, "output"))

    obj = _extract_json_object(body)
    if obj is None:
        issues.append("Output does not contain a valid JSON object")
        return None, think, issues

    # Allow teacher models that put private reasoning in `_think`
    if "_think" in obj:
        inline_think = obj.pop("_think")
        if isinstance(inline_think, str) and not think:
            think = inline_think

    # Strip explicit JSON null values on optional keys (never strip required id/body_check)
    for opt_key in list(obj.keys()):
        if opt_key not in ("id", "body_check") and opt_key in ALLOWED_DECISION_KEYS and obj[opt_key] is None:
            obj.pop(opt_key)

    if obj.get("id") != expected_event_id:
        issues.append(f"Decision id {obj.get('id')!r} does not match expected {expected_event_id!r}")

    unknown = sorted(set(obj.keys()) - ALLOWED_DECISION_KEYS)
    if unknown:
        issues.append(f"Unexpected decision keys: {', '.join(unknown)}")

    for text_key in ("action", "outcome", "reply"):
        if text_key in obj and not isinstance(obj[text_key], str):
            issues.append(f"{text_key} must be a string")

    # SLM/LLM-neutral presentation normalization (recorded, never drops speech).
    pres = obj.get("presentation")
    if isinstance(pres, dict):
        if "feels" in pres:
            feels_val = pres.pop("feels")
            if isinstance(feels_val, str) and feels_val.strip() and not pres.get("emotion"):
                pres["emotion"] = feels_val
        for beat_key in ("does", "emotion", "tell"):
            raw_beat = pres.get(beat_key)
            if isinstance(raw_beat, str) and "*" in raw_beat:
                pres[beat_key] = " ".join(raw_beat.replace("*", "").split())
        raw_says = pres.get("says")
        if isinstance(raw_says, str) and "*" in raw_says:
            rest = raw_says
            lifted: List[str] = []
            while True:
                m = re.match(r"^\s*\*([^*\n]+)\*\s*", rest)
                if not m:
                    break
                inner = m.group(1).strip()
                if inner:
                    lifted.append(inner)
                rest = rest[m.end() :]
            if lifted and not (isinstance(pres.get("does"), str) and pres["does"].strip()):
                pres["does"] = " ".join(lifted)
            if "*" in rest:
                rest = re.sub(r"\*([^*\n]+)\*", r"\1", rest).replace("*", "")
            pres["says"] = rest.strip()

    appraisal = obj.get("appraisal")
    if appraisal is not None:
        if not isinstance(appraisal, dict):
            issues.append("appraisal must be an object")
        else:
            for key in list(appraisal.keys()):
                val = appraisal[key]
                if key not in VALID_APPRAISAL_KEYS:
                    appraisal.pop(key, None)
                    continue
                if isinstance(val, str):
                    try:
                        val = float(val.strip())
                    except ValueError:
                        issues.append(f"Appraisal {key} out of range 0..100: {val!r}")
                        continue
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    issues.append(f"Appraisal {key} out of range 0..100: {val!r}")
                else:
                    appraisal[key] = max(0.0, min(100.0, float(val)))

    activity = obj.get("activity")
    activity_op: Optional[str] = None
    if activity is not None:
        if not isinstance(activity, dict):
            issues.append("activity must be an object")
        else:
            activity_op = activity.get("op")
            if activity_op not in VALID_ACTIVITY_OPS:
                issues.append(f"Invalid activity.op: {activity_op!r}")

    experience = obj.get("experience")
    stimulus: Optional[Dict[str, Any]] = None
    if experience is not None:
        if not isinstance(experience, dict):
            issues.append("experience must be an object")
        else:
            raw_stim = experience.get("stimulus")
            if raw_stim is not None:
                if not isinstance(raw_stim, dict):
                    issues.append("experience.stimulus must be an object")
                else:
                    stimulus = raw_stim
                    somatic_map = stimulus.get("somatic_map")
                    if somatic_map is not None:
                        if not isinstance(somatic_map, dict):
                            issues.append("experience.stimulus.somatic_map must be an object")
                        else:
                            for loc, sens_dict in somatic_map.items():
                                if not is_valid_somatic_location(loc):
                                    issues.append(f"Invalid somatic_map region: {loc!r}")
                                if not isinstance(sens_dict, dict):
                                    issues.append(f"somatic_map[{loc!r}] must be an object of sensation: intensity")
                                else:
                                    for s_name, s_val in sens_dict.items():
                                        if not isinstance(s_name, str) or not s_name.strip():
                                            issues.append(f"somatic_map[{loc!r}] has empty sensation name")
                                        if isinstance(s_val, bool) or not isinstance(s_val, (int, float)) or not (0 <= s_val <= 100):
                                            issues.append(f"somatic_map[{loc!r}][{s_name!r}] intensity out of range 0..100: {s_val!r}")
            if activity_op == "start":
                has_food = "food_intake" in experience or (
                    isinstance(stimulus, dict) and "food_intake" in stimulus
                )
                if has_food:
                    issues.append("food_intake must not be set when activity.op is 'start'")
            if "appraisal" in obj and "appraisal" in experience:
                issues.append("Supply appraisal once, not in both top-level and experience")

    # Signed body_check validation and cross-checks
    raw_bc = obj.get("body_check")
    if raw_bc is None:
        if require_body_check:
            issues.append('missing required body_check ({"ate": bool, "slept": bool, "sensation": "none"|"felt"})')
    elif not isinstance(raw_bc, dict):
        issues.append("body_check must be an object with exact keys ate, slept, sensation")
    else:
        if set(raw_bc.keys()) != {"ate", "slept", "sensation"}:
            issues.append("body_check requires exact keys: ate, slept, sensation")
        else:
            if type(raw_bc["ate"]) is not bool or type(raw_bc["slept"]) is not bool:
                issues.append("body_check.ate and body_check.slept must be booleans")
            if raw_bc["sensation"] not in ("none", "felt"):
                issues.append('body_check.sensation must be "none" or "felt"')
            if type(raw_bc["ate"]) is bool and type(raw_bc["slept"]) is bool and raw_bc["sensation"] in ("none", "felt"):
                has_food_stim = isinstance(stimulus, dict) and "food_intake" in stimulus
                if has_food_stim and raw_bc["ate"] is False:
                    issues.append("body_check.ate is false while food_intake is recorded in experience.stimulus")
                if raw_bc["slept"]:
                    act_sleeping = isinstance(activity, dict) and activity.get("state") == "sleeping"
                    req_body, _ = extract_body_and_affect(request_payload) if isinstance(request_payload, dict) else ({}, {})
                    req_sleeping = req_body.get("activity") == "sleeping"
                    if not (act_sleeping or req_sleeping):
                        issues.append("body_check.slept is true without a sleeping activity this turn")
                if raw_bc["sensation"] == "felt":
                    has_body_field = isinstance(stimulus, dict) and bool(BODY_STIMULUS_FIELDS & set(stimulus.keys()))
                    if not has_body_field:
                        issues.append('body_check.sensation is "felt" without a bodily field in experience.stimulus')

    # Endogenous behavior validation
    behavior_obj = obj.get("behavior")
    if behavior_obj is not None:
        if not isinstance(behavior_obj, dict):
            issues.append("behavior must be an object")
        else:
            b_choice = behavior_obj.get("choice")
            if b_choice is not None and b_choice not in VALID_BEHAVIOR_CHOICES:
                issues.append(f"Invalid behavior.choice: {b_choice!r}")

    # need_deferral validation
    need_def = obj.get("need_deferral")
    if need_def is not None:
        if isinstance(need_def, dict):
            def_items = [need_def]
        elif isinstance(need_def, list) and all(isinstance(item, dict) for item in need_def):
            def_items = need_def
        else:
            def_items = []
            issues.append("need_deferral must be an object or array of objects")
        for idx, item in enumerate(def_items):
            need_name = item.get("need")
            if need_name not in VALID_PRESSING_NEEDS:
                issues.append(f"need_deferral[{idx}].need must be one of {', '.join(VALID_PRESSING_NEEDS)}")
            reason = item.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                issues.append(f"need_deferral[{idx}].reason must be a non-empty string")

    goal_events = obj.get("goal_events")
    if goal_events is not None:
        if not isinstance(goal_events, dict):
            issues.append("goal_events must be an object keyed by goal ID")
        else:
            valid_goal_fields = {"objective", "motivation", "horizon", "progress", "status", "commitment"}
            valid_goal_keys = valid_goal_fields | {"evidence", "choice"}
            valid_goal_statuses = {"active", "blocked", "dormant", "completed", "abandoned"}
            valid_goal_choices = {"pursued", "passed", "prevented"}
            for gid, change in goal_events.items():
                if not isinstance(gid, str) or not gid.strip() or not isinstance(change, dict):
                    issues.append("each goal_events entry must map a non-empty goal ID to an object")
                    continue
                if set(change.keys()) - valid_goal_keys:
                    issues.append(
                        f"goal_events.{gid} has unknown keys (allowed: choice, commitment, evidence, horizon, motivation, objective, progress, status)"
                    )
                if not isinstance(change.get("evidence"), str) or not change["evidence"].strip():
                    issues.append(f"goal_events.{gid} requires a non-empty 'evidence' string")
                if not any(k in change for k in valid_goal_fields) and "choice" not in change:
                    issues.append(
                        f"goal_events.{gid} requires 'choice' or a goal amendment (objective, motivation, horizon, progress, status, commitment)"
                    )
                if "status" in change and change["status"] not in valid_goal_statuses:
                    issues.append(f"goal_events.{gid}.status is invalid")
                if "choice" in change and change["choice"] not in valid_goal_choices:
                    issues.append(f"goal_events.{gid}.choice must be pursued, passed, or prevented")
                if any(not isinstance(v, str) or not v.strip() for v in change.values()):
                    issues.append(f"goal_events.{gid} values must all be non-empty strings")

    motivation_events = obj.get("motivation_events")
    if motivation_events is not None:
        if not isinstance(motivation_events, dict):
            issues.append("motivation_events must be an object keyed by motivation ID")
        else:
            valid_mot_fields = {"reason", "strength", "status"}
            valid_mot_keys = valid_mot_fields | {"evidence"}
            valid_mot_statuses = {"active", "dormant", "abandoned"}
            known_motivations: Optional[Dict[str, Any]] = None
            if isinstance(request_payload, dict):
                for container in (
                    request_payload,
                    request_payload.get("static_prefix"),
                    request_payload.get("dynamic_turn"),
                ):
                    if isinstance(container, dict) and isinstance(container.get("motivations"), dict):
                        known_motivations = container["motivations"]
                        break
            for mid, change in motivation_events.items():
                if not isinstance(mid, str) or not mid.strip() or not isinstance(change, dict):
                    issues.append("each motivation_events entry must map a non-empty ID to an object")
                    continue
                if set(change.keys()) - valid_mot_keys:
                    issues.append(
                        f"motivation_events.{mid} has unknown keys (allowed: evidence, reason, strength, status)"
                    )
                if not isinstance(change.get("evidence"), str) or not change["evidence"].strip():
                    issues.append(f"motivation_events.{mid} requires a non-empty 'evidence' string")
                present_fields = {k for k in valid_mot_fields if k in change}
                if not present_fields:
                    issues.append(
                        f"motivation_events.{mid} requires at least one change field (reason, strength, or status)"
                    )
                if known_motivations is not None and mid not in known_motivations and "reason" not in present_fields:
                    issues.append(
                        f"motivation_events.{mid} is a new motivation and requires a non-empty 'reason' string"
                    )
                if "reason" in change and (not isinstance(change["reason"], str) or not change["reason"].strip()):
                    issues.append(f"motivation_events.{mid}.reason must be a non-empty string")
                if "strength" in change and (type(change["strength"]) is not int or not 0 <= change["strength"] <= 100):
                    issues.append(f"motivation_events.{mid}.strength must be an integer 0..100")
                if "status" in change and change["status"] not in valid_mot_statuses:
                    issues.append(f"motivation_events.{mid}.status is invalid")

    if "plans" in obj and obj["plans"] is None:
        obj.pop("plans")
    plans = obj.get("plans")
    if plans is not None:
        if not isinstance(plans, list) or any(not isinstance(plan, dict) for plan in plans):
            issues.append("plans must be an array of objects")
        else:
            def _parse_iso(ts: str) -> Optional[datetime]:
                try:
                    dt = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
                    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
                except ValueError:
                    return None

            req_at_raw: Optional[str] = None
            if isinstance(request_payload, dict):
                for container in (request_payload, request_payload.get("dynamic_turn")):
                    if isinstance(container, dict) and isinstance(container.get("at"), str):
                        req_at_raw = container["at"]
                        break
            req_at_dt = _parse_iso(req_at_raw) if req_at_raw else None

            for idx, plan in enumerate(plans):
                pid = plan.get("id")
                if not isinstance(pid, str) or not pid.strip() or pid.startswith("idle:"):
                    issues.append(
                        f"plans[{idx}].id must be a non-empty string not starting with 'idle:' (or omit 'plans')"
                    )
                pat = plan.get("at")
                if not isinstance(pat, str) or not pat.strip():
                    issues.append(
                        f"plans[{idx}].at must be a non-empty ISO timestamp string (or omit 'plans')"
                    )
                else:
                    plan_dt = _parse_iso(pat)
                    if plan_dt is None:
                        issues.append(
                            f"plans[{idx}].at must be a valid ISO-8601 timestamp (or omit 'plans')"
                        )
                    elif req_at_dt is not None and plan_dt < req_at_dt:
                        issues.append(
                            f"plans[{idx}].at ({pat}) cannot be earlier than current time {req_at_raw} (or omit 'plans')"
                        )
                if "context" in plan and not isinstance(plan["context"], str):
                    issues.append(f"plans[{idx}].context must be a string")

    if "learning" in obj and (obj["learning"] is None or obj["learning"] == {}):
        obj.pop("learning")
    learning = obj.get("learning")
    if learning is not None:
        if not isinstance(learning, dict):
            issues.append("learning must be an object (or omit 'learning' if nothing new was learned)")
        else:
            topic = learning.get("topic")
            if not isinstance(topic, str) or not topic.strip():
                issues.append("learning.topic must be a non-empty string (or omit 'learning')")
            observation = learning.get("observation")
            if not isinstance(observation, str) or not observation.strip():
                issues.append("learning.observation must be a non-empty string (or omit 'learning')")
            sources = learning.get("sources")
            if sources is not None:
                if not isinstance(sources, list) or any(not isinstance(s, str) for s in sources):
                    issues.append("learning.sources must be an array of strings")

    if "remember" in obj:
        raw_rem = obj["remember"]
        if isinstance(raw_rem, dict):
            rem_items = [raw_rem]
        elif isinstance(raw_rem, list) and all(isinstance(item, dict) for item in raw_rem):
            rem_items = raw_rem
        else:
            rem_items = []
            issues.append("remember must be a memory object or array of memory objects")
        for item in rem_items:
            mem_id = item.get("id")
            if mem_id is not None:
                if not isinstance(mem_id, str) or not mem_id.strip():
                    issues.append("remember.id must be a non-empty string")
                elif mem_id.strip().startswith("dream:"):
                    issues.append("remember.id cannot start with reserved prefix 'dream:'")
            kind = item.get("kind", "detailed")
            if not isinstance(kind, str) or kind.strip() not in VALID_REMEMBER_KINDS:
                issues.append("remember.kind must be detailed, footnote, or dream")
            summary = item.get("summary")
            if not isinstance(summary, str) or not summary.strip():
                issues.append("remember.summary must be a non-empty string")
            cues = item.get("cues")
            has_cues = (
                isinstance(cues, str) and bool(cues.strip())
            ) or (
                isinstance(cues, list)
                and any(isinstance(c, str) and c.strip() for c in cues)
            )
            if not has_cues:
                issues.append("remember.cues must include at least one recall cue")

    reply = obj.get("reply")
    if require_reply and (not isinstance(reply, str) or not reply.strip()):
        issues.append("incoming event requires a non-empty reply string")
    if isinstance(reply, str):
        if check_jargon:
            issues.extend(check_reply_jargon(reply))
        if request_payload is not None:
            violation = check_character_consistency(request_payload, reply)
            if violation == "reactive_anti_concession":
                issues.append(
                    "reply concedes under acute pressure (reactive_anti_concession); "
                    "render the character's raw reflex, refusal, or silence instead"
                )
            elif violation == "emotion_contradiction":
                issues.append(
                    "reply asserts a feeling contradicting the dominant emotion "
                    "(emotion_contradiction); render what the body actually feels"
                )
            elif violation == "off_page_matrix" and not check_jargon:
                issues.append("reply leaks framework terminology (off_page_matrix)")
        if identity_anchor:
            copied_field = check_copied_anchor_words(identity_anchor, reply)
            if copied_field:
                issues.append(
                    f"reply copies 8+ consecutive words from identity_anchor field {copied_field}"
                )
        if recent_replies:
            repeated = check_repeated_reply_phrase(recent_replies, reply)
            if repeated:
                issues.append(
                    f"reply repeats phrase {repeated!r} from recent turns; vary your phrasing"
                )
            repeated_opener = check_repeated_reply_opener(recent_replies, reply)
            if repeated_opener:
                issues.append(
                    f"reply repeats opener {repeated_opener!r} from recent turns; vary your opening beat"
                )

    if character_id and "character_id" not in obj:
        obj["character_id"] = character_id

    return (obj if not issues else None), think, issues
