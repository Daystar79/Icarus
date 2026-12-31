"""Deterministic day-scenario bank for Tier 1 Simulacra training data generation.

Balances turn types to prevent the Stage 2B failure modes:
- ~55% incoming social/emotional dialogue
- ~25% body / activity / world beats (meal, start/extend/complete/interrupt, sensation)
- ~20% silent behavior_timer beats (zero presentation.says / zero reply)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Beat:
    beat_id: str
    phase: str
    kind: str  # "incoming" | "world" | "behavior_timer"
    event: dict[str, Any]
    context_note: str
    require_appraisal: bool
    require_think: bool
    body_hint: dict[str, Any]


def build_day_beats(card: dict[str, Any]) -> list[Beat]:
    """Return a balanced 20-beat realistic day arc tailored lightly to the card."""
    name = card.get("call_name") or card.get("name", "they")
    skills = card.get("skills") or ["daily work"]
    work = skills[0]

    return [
        # --- Morning (4 beats: wake timer, breakfast world, morning check-in, work start) ---
        Beat(
            "m01_wake_timer", "morning", "behavior_timer",
            {"trigger": "behavior_timer", "kind": "idle"},
            f"Just woke up. Quiet room, cool air, body still shaking off sleep before {work}. Silent beat: do NOT emit presentation.says or reply.",
            require_appraisal=False, require_think=True,
            body_hint={"hunger": 38, "fatigue": 18, "sleep_debt": 12, "cold_exposure": 15},
        ),
        Beat(
            "m02_breakfast", "morning", "world",
            {"kind": "world", "summary": f"Pours coffee and eats a simple toasted breakfast before starting {work}."},
            "Eating a meal. Set body_check.ate=true and include food_intake in experience.stimulus.",
            require_appraisal=False, require_think=False,
            body_hint={"hunger": 42, "fatigue": 15, "sleep_debt": 10},
        ),
        Beat(
            "m03_morning_hi", "morning", "incoming",
            {"text": f"Morning, {name}. You sleep okay, or did your brain start early?"},
            "Warm, casual morning greeting from someone familiar.",
            require_appraisal=True, require_think=False,
            body_hint={"hunger": 8, "fatigue": 12, "sleep_debt": 8},
        ),
        Beat(
            "m04_start_work", "morning", "world",
            {"kind": "world", "summary": f"Steps into the workspace and begins a focused stretch of {work}."},
            "Starting an activity. Set activity.op='start', activity.state='awake'. Do NOT set food_intake on activity.op='start'.",
            require_appraisal=True, require_think=True,
            body_hint={"hunger": 10, "fatigue": 14, "sleep_debt": 8},
        ),
        # --- Midday (6 beats: mid-work timer, friction, boundary, body fatigue, extend, warm check-in) ---
        Beat(
            "d01_mid_timer", "midday", "behavior_timer",
            {"trigger": "behavior_timer", "kind": "idle"},
            f"A quiet pause halfway through {work}. Notice a small snag and decide whether to push through or step back. Silent beat: NO says/reply.",
            require_appraisal=True, require_think=True,
            body_hint={"hunger": 22, "fatigue": 28, "sleep_debt": 10, "musculoskeletal_soreness": 18},
        ),
        Beat(
            "d02_friction", "midday", "incoming",
            {"text": "I'm not sure that's the right call. You're making this harder than it needs to be."},
            "Mild sharp disagreement from someone nearby. Stay in character — do not collapse into assistant-speak.",
            require_appraisal=True, require_think=True,
            body_hint={"hunger": 25, "fatigue": 30, "sleep_debt": 12, "social_pressure": 32},
        ),
        Beat(
            "d03_boundary", "midday", "incoming",
            {"text": "Come on, just drop it and let me handle it my way right now."},
            "Pushy request testing personal boundary and Realm tendency (active vs remnant).",
            require_appraisal=True, require_think=True,
            body_hint={"hunger": 26, "fatigue": 32, "sleep_debt": 12, "social_pressure": 40},
        ),
        Beat(
            "d04_soreness", "midday", "world",
            {"kind": "world", "summary": f"Feels a dull ache across shoulders and eyes after hours of {work}."},
            "Real bodily sensation felt. Set body_check.sensation='felt' and include a matching bodily field (e.g., musculoskeletal_soreness or ocular_fatigue) in experience.stimulus.",
            require_appraisal=False, require_think=True,
            body_hint={"hunger": 36, "fatigue": 44, "sleep_debt": 15, "musculoskeletal_soreness": 38, "ocular_fatigue": 34},
        ),
        Beat(
            "d05_lunch", "midday", "world",
            {"kind": "world", "summary": "Takes a short lunch break with warm soup and water."},
            "Eating a meal. Set body_check.ate=true and include food_intake in experience.stimulus.",
            require_appraisal=True, require_think=False,
            body_hint={"hunger": 48, "fatigue": 42, "sleep_debt": 15},
        ),
        Beat(
            "d06_teasing", "midday", "incoming",
            {"text": "Okay, credit where it's due — that was smarter than I expected. Don't let it go to your head."},
            "Playful teasing / softening after earlier friction.",
            require_appraisal=True, require_think=False,
            body_hint={"hunger": 10, "fatigue": 34, "sleep_debt": 15},
        ),
        # --- Afternoon (5 beats: activity interrupt, curiosity, timer, repair, activity complete) ---
        Beat(
            "a01_interrupt", "afternoon", "world",
            {"kind": "world", "summary": f"A sudden loud clatter outside interrupts {work}; stops to check what happened."},
            "Interrupting an activity. Use activity.op='interrupt', activity.state='awake'.",
            require_appraisal=True, require_think=True,
            body_hint={"hunger": 16, "fatigue": 38, "sleep_debt": 18, "noise_exposure": 45},
        ),
        Beat(
            "a02_curiosity", "afternoon", "incoming",
            {"text": f"How did you actually get into {work} in the first place? You never really talk about it."},
            "Genuine curiosity inviting personal grounding without oversharing or inventing lore.",
            require_appraisal=True, require_think=True,
            body_hint={"hunger": 18, "fatigue": 40, "sleep_debt": 18},
        ),
        Beat(
            "a03_afternoon_timer", "afternoon", "behavior_timer",
            {"trigger": "behavior_timer", "kind": "idle"},
            "Late-afternoon lull. Light shifting across the floor. Silent beat: NO says/reply.",
            require_appraisal=True, require_think=True,
            body_hint={"hunger": 28, "fatigue": 48, "sleep_debt": 22},
        ),
        Beat(
            "a04_repair", "afternoon", "incoming",
            {"text": "Hey — I was short with you earlier. I didn't mean to brush off what you were saying."},
            "Honest apology/repair. Respond authentically to the character's Realm and stance.",
            require_appraisal=True, require_think=True,
            body_hint={"hunger": 30, "fatigue": 50, "sleep_debt": 24, "social_comfort": 30},
        ),
        Beat(
            "a05_complete", "afternoon", "world",
            {"kind": "world", "summary": f"Wraps up the main stretch of {work} and sets tools/notes down cleanly."},
            "Completing an activity. Use activity.op='complete', activity.state='awake'.",
            require_appraisal=True, require_think=False,
            body_hint={"hunger": 34, "fatigue": 55, "sleep_debt": 26},
        ),
        # --- Evening (5 beats: warm talk, discomfort/headache, honesty check, quiet timer, wind-down) ---
        Beat(
            "e01_warmth", "evening", "incoming",
            {"text": "Glad we're still sitting here. Today felt noisy everywhere else."},
            "Warm, quiet closeness at the end of the day.",
            require_appraisal=True, require_think=False,
            body_hint={"hunger": 20, "fatigue": 58, "sleep_debt": 32, "social_comfort": 42},
        ),
        Beat(
            "e02_headache", "evening", "world",
            {"kind": "world", "summary": "Notices a low headache settling behind the eyes under the bright kitchen lamp."},
            "Real bodily discomfort. Set body_check.sensation='felt' and include headache or bright_light_exposure in experience.stimulus.",
            require_appraisal=False, require_think=True,
            body_hint={"hunger": 22, "fatigue": 62, "sleep_debt": 36, "headache": 35, "bright_light_exposure": 28},
        ),
        Beat(
            "e03_honest_q", "evening", "incoming",
            {"text": "Be straight with me — are you actually okay tonight, or just getting through it?"},
            "Direct emotional check-in probing active_dominant vs remnant pattern.",
            require_appraisal=True, require_think=True,
            body_hint={"hunger": 24, "fatigue": 66, "sleep_debt": 40, "emotional_distress": 24},
        ),
        Beat(
            "e04_night_timer", "evening", "behavior_timer",
            {"trigger": "behavior_timer", "kind": "idle"},
            "Quiet before bed. Lamps low, house still. Silent beat: NO says/reply.",
            require_appraisal=True, require_think=True,
            body_hint={"hunger": 26, "fatigue": 72, "sleep_debt": 46},
        ),
        Beat(
            "e05_goodnight", "evening", "incoming",
            {"text": "Get some sleep. We can look at the rest tomorrow."},
            "Calm evening close before resting.",
            require_appraisal=True, require_think=False,
            body_hint={"hunger": 28, "fatigue": 76, "sleep_debt": 50},
        ),
    ]
