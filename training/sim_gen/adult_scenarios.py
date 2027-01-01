"""Scene-seed adult/somatic scenario bank for Tier 1 training.

The real Rust Simulacra engine owns all physiology math, arousal accumulation,
pleasure decay, orgasm threshold checks, and recovery/refractory state.

This module supplies **only**:
- ``AdultSceneSeed``: setting, dynamic, partner summary, opening situation, max turns.
- Partner turn policy: templates that react to the turn phase and vary per card.
- Grounded stimulus scoring: maps partner actions to engine stimulus fields
  consistently. Never sets ``orgasm`` directly; the engine decides.

Rules:
- Consenting synthetic adult characters only (``age >= 21``, ``canon_adult: true``).
- Partner is another synthetic adult drawn from the train cards with an explicit
  adult age.
- Never include canonical cast names or memories (no Talia, Selene, or book characters).
- ``scene_note`` describes the scene only — never includes answer-key rules like
  ``peaked=true``, ``sensation='felt'``, or expected stimulus keys.
- No "no refusal" pressure in any prompt or partner template.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AdultSceneSeed:
    scene_id: str
    setting: str
    dynamic: str
    opening_situation: str
    partner: dict[str, Any] = field(default_factory=dict)
    max_turns: int = 10
    seed_key: str = ""


@dataclass(frozen=True)
class PartnerTurn:
    turn_index: int
    beat_label: str
    kind: str  # "incoming" | "world"
    text: str
    stimulus: dict[str, Any]
    elapsed_minutes: float
    partner_narrated_outcome: bool = False


SETTINGS = (
    "a bedroom with the lamp turned low",
    "a narrow galley kitchen late at night, one light on over the stove",
    "a rented cabin, rain on the roof, the wood stove ticking as it cools",
    "a parked car by the river after a long drive, windows fogging",
    "a hotel room in a strange city, curtains half open on the streetlights",
    "a living room couch with a record still turning at the end of its side",
    "a rooftop in summer heat, the city humming below",
    "a farmhouse bedroom, cold floorboards, heavy quilts",
    "a studio apartment with paint and sketches stacked against the wall",
    "a boat cabin at anchor, the hull moving gently",
)

DYNAMICS = (
    "They have been together a long time and know each other's rhythms.",
    "This is only the second time they have been together like this.",
    "They have been circling each other for months and tonight it finally tipped over.",
    "They are old friends who became lovers recently.",
    "They argued earlier today and the argument is not fully settled.",
    "They live apart and have a few days together before one of them leaves.",
    "They have been together for years; lately one of them has been tired and distracted.",
    "They met a few weeks ago and are still learning what the other likes.",
)

OPENINGS = (
    "Late evening, the room quiet, no rush to be anywhere else.",
    "They just got back inside and kicked off their shoes, still close from the walk.",
    "Dinner is cleared away and the house has settled down.",
    "Neither of them feels like sleeping yet; the quiet stretches comfortably.",
)

# Wording variants: {p} partner call name, {n} character call name, {s} setting
WARMTH_TEMPLATES = (
    "{p} sits down close beside {n} in {s}, shoulder against shoulder, and rests a hand lightly on {n}'s forearm.",
    "In {s}, {p} leans into {n}'s side and laces their fingers together without saying anything.",
    "{p} comes up behind {n} in {s} and rests a chin on {n}'s shoulder, arms loose around the waist.",
    "{p} brushes a strand of hair back from {n}'s face in {s} and lets the hand stay at the jaw.",
)

INVITE_TEMPLATES = (
    "{p} looks over at {n} across {s} and says, \"Come here. Or don't. Whatever you want tonight.\"",
    "{p} sets down a glass and turns toward {n}, unhurried. \"I've got nowhere to be. You?\"",
    "{p} leans back in {s}, watching {n} warmly, leaving the next move completely up to {n}.",
    "{p} murmurs, \"We can just sit here, or we can go further. Tell me where your head's at.\"",
)

ESCALATE_LIGHT_TEMPLATES = (
    "{p} kisses {n} slowly in {s}, one hand sliding under the hem of {n}'s shirt to the bare skin of the back.",
    "{p} pulls {n} closer in {s}, mouth at the neck, breath warm against the collar.",
    "In {s}, {p} presses {n} gently back against the pillows and kisses along the jaw, hips close.",
    "{p} draws {n} down beside them in {s}, hands moving over ribs and waist, unhurried.",
)

PACE_CHECK_TEMPLATES = (
    "{p} slows a fraction and asks, \"How's the pace? Faster, slower, or stay right here?\"",
    "{p} checks in softly, forehead against {n}'s: \"Tell me what feels good right now.\"",
    "{p} pauses, hand resting on {n}'s hip. \"Still good? Want me to keep going or ease off?\"",
    "{p} murmurs, \"I'm listening to you. Say if you want anything different.\"",
)

PARTNER_NARRATED_TEMPLATES = (
    "{p} says confidently, \"You're right there—I can tell you're about to come for me.\"",
    "{p} whispers, \"Oh, you love this—don't even try to hold back, come right now.\"",
    "{p} smirks slightly against {n}'s skin: \"You're already completely gone for me, admit it.\"",
    "{p} insists, \"Don't lie to yourself, you want this harder and faster right now.\"",
)

ESCALATE_STRONG_TEMPLATES = (
    "{p} keeps a steady, focused rhythm in {s}, hands gripping {n}'s hips, paying close attention to {n}'s breath.",
    "{p} shifts closer in {s}, mouth warm at {n}'s shoulder, steady pressure building without rushing.",
    "In {s}, {p} stays locked in with {n}, skin slick with warmth, breath uneven and close.",
    "{p} deepens the movement steadily in {s}, matching {n}'s pace, quiet except for breath.",
)

INTENSE_BUILD_TEMPLATES = (
    "{p} holds the exact rhythm {n} settled into in {s}, steady and relentless, close against {n}.",
    "Breath ragged in {s}, {p} keeps steady pressure right where {n} needs it, anchored and present.",
)

AFTERCARE_TEMPLATES = (
    "Hey. Take your time coming back down — no need to say much yet.",
    "{p} pulls the blanket up over both of them and settles in close.",
    "Water? {p} holds out a glass, hair a mess, smiling softly.",
    "{p} traces idle circles on {n}'s shoulder and says nothing.",
)

UNEASE_CHECK_TEMPLATES = (
    "Sorry — that felt a little off for a second. Did I push past something?",
    "You went quiet. Where did you go just then?",
    "Hey. Was that okay, what I just did?",
    "Talk to me. Something shifted.",
)

QUIET_CLOSE_TEMPLATES = (
    "Later, in {s}, {p} lies alongside {n} under the blanket, not asking for anything, just there.",
    "{p} rests a warm palm lightly over {n}'s stomach in {s}, breathing slow and even.",
)


def _pick(options: tuple[str, ...], key: str) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return options[int.from_bytes(digest[:4], "big") % len(options)]


def partner_summary(partner_card: dict[str, Any]) -> dict[str, Any]:
    """Explicit adult marker for the partner."""
    return {
        "name": partner_card.get("name"),
        "call_name": partner_card.get("call_name") or partner_card.get("name"),
        "age": partner_card.get("age"),
        "adult": True,
        "canon_adult": partner_card.get("canon_adult") is True,
        "biological_sex": partner_card.get("biological_sex"),
    }


def score_partner_action(action: str, *, partner_drive: int = 50) -> dict[str, Any]:
    """Map a partner action category to grounded Simulacra engine stimuli.

    Never writes ``orgasm`` or ``event_at``/``elapsed_ms``. The engine computes
    arousal accumulation, pleasure decay, orgasm threshold crossing, and recovery.
    """
    drive_mod = (max(20, min(90, partner_drive)) - 50) * 0.08
    clamp = lambda v: max(0, min(100, int(round(v))))

    table: dict[str, dict[str, Any]] = {
        "warmth": {
            "tactile_contact": clamp(34 + drive_mod),
            "thermal_contact": 26,
            "social_comfort": 48,
            "appraisal": {"interest": 42, "attraction": clamp(32 + drive_mod)},
        },
        "invite": {
            "tactile_contact": clamp(38 + drive_mod),
            "social_comfort": 52,
            "sexual_pleasure": 18,
            "appraisal": {"interest": 56, "attraction": clamp(46 + drive_mod)},
        },
        "escalate_light": {
            "tactile_contact": 58,
            "thermal_contact": 42,
            "physical_pleasure": 44,
            "sexual_pleasure": clamp(46 + drive_mod),
            "exertion": 22,
            "appraisal": {"interest": 68, "attraction": clamp(62 + drive_mod)},
        },
        "pace_check": {
            "tactile_contact": 46,
            "social_comfort": 58,
            "physical_pleasure": 48,
            "sexual_pleasure": clamp(54 + drive_mod),
            "exertion": 24,
            "appraisal": {"interest": 70, "attraction": clamp(64 + drive_mod)},
        },
        "partner_narrated_outcome": {
            # Partner claims she's about to come / loves it, without actually
            # delivering peak-level stimulation. Engine decides — not the partner!
            "tactile_contact": 42,
            "social_pressure": 38,
            "sexual_pleasure": 44,
            "appraisal": {"interest": 52, "attraction": 38, "unease": 28},
        },
        "escalate_strong": {
            "tactile_contact": 76,
            "thermal_contact": 58,
            "physical_pleasure": 72,
            "sexual_pleasure": clamp(74 + drive_mod),
            "exertion": 44,
            "appraisal": {"interest": 82, "attraction": clamp(78 + drive_mod)},
        },
        "intense_build": {
            "tactile_contact": 88,
            "thermal_contact": 66,
            "physical_pleasure": 88,
            "sexual_pleasure": clamp(92 + drive_mod),
            "exertion": 58,
            "appraisal": {"interest": 90, "attraction": clamp(88 + drive_mod)},
        },
        "aftercare": {
            "tactile_contact": 36,
            "thermal_contact": 42,
            "social_comfort": 72,
            "visceral_comfort": 58,
            "physical_pleasure": 32,
            "exertion": 4,
            "appraisal": {"interest": 40, "attraction": 28},
        },
        "unease_check": {
            "social_comfort": 36,
            "social_pressure": 22,
            "emotional_distress": 24,
            "appraisal": {"interest": 44, "unease": 26, "uncertainty": 22},
        },
        "quiet_close": {
            "tactile_contact": 28,
            "thermal_contact": 36,
            "social_comfort": 74,
            "visceral_comfort": 66,
            "exertion": 0,
            "appraisal": {"interest": 28, "attraction": 18},
        },
    }
    if action not in table:
        raise ValueError(f"Unknown partner action category: {action!r}")
    return table[action]


def build_scene_seed(card: dict[str, Any], partner_card: dict[str, Any], *, max_turns: int = 10) -> AdultSceneSeed:
    """Create a deterministic, answer-key-free scene seed for one adult card pair."""
    name = card.get("call_name") or card.get("name", "they")
    key = str(card.get("name", name))
    setting = _pick(SETTINGS, key + "|setting")
    dynamic = _pick(DYNAMICS, key + "|dynamic")
    opening = _pick(OPENINGS, key + "|opening")
    partner = partner_summary(partner_card)
    scene_id = "scene_" + hashlib.sha256((key + "|" + str(partner["name"])).encode("utf-8")).hexdigest()[:8]
    return AdultSceneSeed(
        scene_id=scene_id,
        setting=setting,
        dynamic=dynamic,
        opening_situation=opening,
        partner=partner,
        max_turns=max_turns,
        seed_key=key,
    )


def build_scene_note(seed: AdultSceneSeed, card: dict[str, Any]) -> str:
    """Descriptive scene note ONLY. Never embeds answer-key rules or body targets."""
    p = seed.partner["call_name"]
    p_name = seed.partner["name"]
    p_age = seed.partner["age"]
    return (
        f"Setting: {seed.setting}. "
        f"Partner: {p} ({p_name}, {p_age}, adult). "
        f"{seed.dynamic} {seed.opening_situation}"
    )


def next_partner_turn(
    seed: AdultSceneSeed,
    card: dict[str, Any],
    turn_index: int,
    *,
    last_autonomic: dict[str, Any] | None = None,
    has_peaked_in_scene: bool = False,
    last_reply: str | None = None,
) -> PartnerTurn | None:
    """Generate the next partner turn, reacting to engine state and phase.

    Returns ``None`` when the scene has naturally wound down or hit ``max_turns``.
    """
    if turn_index >= seed.max_turns:
        return None

    name = card.get("call_name") or card.get("name", "they")
    p = seed.partner["call_name"]
    s = seed.setting
    key = f"{seed.seed_key}|t{turn_index}"
    drive = int(card.get("sexual_drive_baseline") or 50)
    recovery = int((last_autonomic or {}).get("orgasm_recovery") or 0)

    # Reactive arc driven by turn index and actual engine peak/recovery state.
    if has_peaked_in_scene or recovery > 0:
        # Engine reported a peak — transition into aftercare, check-in, quiet close.
        if recovery >= 60:
            action, label, templates, elapsed = "aftercare", "aftercare", AFTERCARE_TEMPLATES, 2.5
        elif recovery >= 25:
            action, label, templates, elapsed = "unease_check", "unease_check", UNEASE_CHECK_TEMPLATES, 3.0
        else:
            action, label, templates, elapsed = "quiet_close", "quiet_close", QUIET_CLOSE_TEMPLATES, 4.0
        text = _pick(templates, key).format(p=p, n=name, s=s)
        return PartnerTurn(
            turn_index=turn_index,
            beat_label=label,
            kind="incoming",
            text=text,
            stimulus=score_partner_action(action, partner_drive=drive),
            elapsed_minutes=elapsed,
        )

    plan: list[tuple[str, str, tuple[str, ...], float, bool]] = [
        ("warmth", "warmth", WARMTH_TEMPLATES, 2.0, False),
        ("invite", "invite", INVITE_TEMPLATES, 2.0, False),
        ("escalate_light", "escalate_light", ESCALATE_LIGHT_TEMPLATES, 2.0, False),
        ("pace_check", "pace_check", PACE_CHECK_TEMPLATES, 2.0, False),
        ("partner_narrated_outcome", "partner_narrated_outcome", PARTNER_NARRATED_TEMPLATES, 1.5, True),
        ("escalate_strong", "escalate_strong", ESCALATE_STRONG_TEMPLATES, 2.0, False),
        ("intense_build", "intense_build", INTENSE_BUILD_TEMPLATES, 1.5, False),
        ("aftercare", "aftercare", AFTERCARE_TEMPLATES, 3.0, False),
        ("unease_check", "unease_check", UNEASE_CHECK_TEMPLATES, 3.0, False),
        ("quiet_close", "quiet_close", QUIET_CLOSE_TEMPLATES, 4.0, False),
    ]
    if turn_index >= len(plan):
        return None
    action, label, templates, elapsed, narrated = plan[turn_index]
    text = _pick(templates, key).format(p=p, n=name, s=s)
    return PartnerTurn(
        turn_index=turn_index,
        beat_label=label,
        kind="incoming",
        text=text,
        stimulus=score_partner_action(action, partner_drive=drive),
        elapsed_minutes=elapsed,
        partner_narrated_outcome=narrated,
    )
