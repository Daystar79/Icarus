#!/usr/bin/env python3
"""Multi-day circadian schedule and synthetic life arc planner.

Generates a continuous multi-day sequence of beats (wake, meal, conversation
exchanges, solo idle/world events, milestones, and overnight sleep) seeded
purely from synthetic character cards.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Sequence


@dataclass(frozen=True)
class LifeBeat:
    beat_index: int
    day_index: int
    phase: str  # wake | meal | exchange | solo_idle | world | milestone | sleep
    at_iso: str
    target: str  # "a" | "b" | "both"
    turns: int = 1
    turn_gap_minutes: int = 4
    seed_hint: str = ""
    topic: str = ""
    world_stimulus: Dict[str, Any] = field(default_factory=dict)


WORLD_EVENTS: Sequence[Dict[str, Any]] = (
    {
        "hint": "A sudden rain squall rattles the windows and drops the room temperature.",
        "topic": "weather_shift",
        "stimulus": {"cold_exposure": 15},
    },
    {
        "hint": "A neighbor's delivery truck idles loudly outside for ten minutes before moving on.",
        "topic": "street_noise",
        "stimulus": {"noise_exposure": 18},
    },
    {
        "hint": "An afternoon power flicker resets the kitchen clock and dims the lamps for a minute.",
        "topic": "power_flicker",
        "stimulus": {},
    },
    {
        "hint": "Warm late-afternoon sun cuts across the table after a gray morning.",
        "topic": "afternoon_light",
        "stimulus": {"physical_pleasure": 12},
    },
    {
        "hint": "A heavy box shifts while tidying up, leaving a brief twinge in the shoulder.",
        "topic": "minor_strain",
        "stimulus": {"exertion": 22, "physical_pain": 12},
    },
    {
        "hint": "Fresh coffee and toasted bread scent drifts in from the kitchen.",
        "topic": "kitchen_warmth",
        "stimulus": {"physical_pleasure": 14},
    },
    {
        "hint": "An unexpected schedule change frees up an hour in the middle of the afternoon.",
        "topic": "open_hour",
        "stimulus": {},
    },
)

DAY_ARC_THEMES: Sequence[str] = (
    "First shared day: getting each other's rhythm, practical plans, and ordinary small talk.",
    "Day two: picking up a thread from yesterday, noticing habits, and handling a small practical snag.",
    "Mid-week: a busier stretch with mild fatigue, checking in briefly, then unwinding in the evening.",
    "Friction and repair: a minor misunderstanding or mismatched expectation talked through plainly.",
    "Settled familiarity: shared humor, a personal story or craft detail, and quiet companionship.",
    "Weekend pace: slower morning, a longer project or shared meal, looking ahead together.",
    "Week milestone: reflecting lightly on what shifted over the past week and what stays.",
)


def _extract_card_seeds(card: Dict[str, Any]) -> List[str]:
    seeds: List[str] = []
    for key in ("scene_seeds", "pleasure_sources", "physical_pleasure_sources"):
        val = card.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    seeds.append(item.strip())
    goals = card.get("goals")
    if isinstance(goals, dict):
        for g in goals.values():
            if isinstance(g, dict) and isinstance(g.get("objective"), str):
                seeds.append(g["objective"].strip())
    return seeds or ["an ordinary morning at the table with a mug of coffee"]


def build_multi_day_schedule(
    card_a: Dict[str, Any],
    card_b: Dict[str, Any],
    *,
    days: int = 7,
    start_at: datetime | None = None,
    seed: int = 42,
    turns_per_exchange: int = 4,
    include_world_events: bool = True,
) -> List[LifeBeat]:
    """Builds a continuous N-day circadian beat plan for a pair of synthetic characters."""
    if days < 1:
        raise ValueError("days must be >= 1")

    rng = random.Random(seed)
    base_day = (start_at or datetime(2026, 11, 1, 7, 15, tzinfo=timezone.utc)).astimezone(timezone.utc)
    base_day = base_day.replace(hour=7, minute=15, second=0, microsecond=0)

    seeds_a = _extract_card_seeds(card_a)
    seeds_b = _extract_card_seeds(card_b)
    name_a = card_a.get("call_name") or card_a.get("name") or "Character A"
    name_b = card_b.get("call_name") or card_b.get("name") or "Character B"

    beats: List[LifeBeat] = []
    idx = 0

    for day in range(1, days + 1):
        day_start = base_day + timedelta(days=day - 1)
        arc_theme = DAY_ARC_THEMES[(day - 1) % len(DAY_ARC_THEMES)]

        # 1. Morning wake (Day 2+ wakes from overnight sleep activity & may recall a dream)
        wake_min = rng.randint(0, 35)
        wake_time = day_start + timedelta(minutes=wake_min)
        if day > 1:
            beats.append(
                LifeBeat(
                    beat_index=idx,
                    day_index=day,
                    phase="wake",
                    at_iso=wake_time.isoformat(),
                    target="both",
                    turns=1,
                    seed_hint=f"Morning of Day {day}: waking up, stretching, and checking in on the day ahead.",
                    topic=f"day{day}_morning_wake",
                )
            )
            idx += 1

        # 2. Breakfast / morning meal (alternate or both)
        meal_time = day_start.replace(hour=8, minute=rng.randint(10, 40))
        beats.append(
            LifeBeat(
                beat_index=idx,
                day_index=day,
                phase="meal",
                at_iso=meal_time.isoformat(),
                target="both",
                turns=1,
                seed_hint=f"Morning meal on Day {day}: coffee, toast, or a simple hot breakfast before work.",
                topic=f"day{day}_breakfast",
            )
        )
        idx += 1

        # 3. Late morning / midday conversation exchange
        midday_time = day_start.replace(hour=11, minute=rng.randint(15, 50))
        seed_a = seeds_a[(day - 1) % len(seeds_a)]
        beats.append(
            LifeBeat(
                beat_index=idx,
                day_index=day,
                phase="exchange",
                at_iso=midday_time.isoformat(),
                target="both",
                turns=max(2, turns_per_exchange),
                turn_gap_minutes=rng.randint(3, 7),
                seed_hint=f"{arc_theme} {name_a} brings up something from their morning ({seed_a}).",
                topic=f"day{day}_midday_checkin",
            )
        )
        idx += 1

        # 4. Afternoon solo idle or world event
        afternoon_time = day_start.replace(hour=14, minute=rng.randint(30, 55))
        if include_world_events and day % 2 == 1:
            we = WORLD_EVENTS[(day - 1 + rng.randint(0, 2)) % len(WORLD_EVENTS)]
            beats.append(
                LifeBeat(
                    beat_index=idx,
                    day_index=day,
                    phase="world",
                    at_iso=afternoon_time.isoformat(),
                    target="a" if day % 4 == 1 else "b",
                    turns=1,
                    seed_hint=we["hint"],
                    topic=we["topic"],
                    world_stimulus=dict(we["stimulus"]),
                )
            )
            idx += 1
        else:
            beats.append(
                LifeBeat(
                    beat_index=idx,
                    day_index=day,
                    phase="solo_idle",
                    at_iso=afternoon_time.isoformat(),
                    target="both",
                    turns=1,
                    seed_hint=f"Quiet afternoon stretch on Day {day}: solo focus, chores, or pacing energy.",
                    topic=f"day{day}_afternoon_idle",
                )
            )
            idx += 1

        # 5. Dinner / evening meal
        dinner_time = day_start.replace(hour=18, minute=rng.randint(15, 45))
        beats.append(
            LifeBeat(
                beat_index=idx,
                day_index=day,
                phase="meal",
                at_iso=dinner_time.isoformat(),
                target="both",
                turns=1,
                seed_hint=f"Evening dinner on Day {day}: sitting down for a warm meal after the day's work.",
                topic=f"day{day}_dinner",
            )
        )
        idx += 1

        # 6. Evening conversation (longer; milestone on even days or final day)
        evening_time = day_start.replace(hour=20, minute=rng.randint(0, 35))
        seed_b = seeds_b[(day - 1) % len(seeds_b)]
        is_milestone = (day % 2 == 0) or (day == days)
        beats.append(
            LifeBeat(
                beat_index=idx,
                day_index=day,
                phase="milestone" if is_milestone else "exchange",
                at_iso=evening_time.isoformat(),
                target="both",
                turns=max(2, turns_per_exchange + (2 if is_milestone else 0)),
                turn_gap_minutes=rng.randint(3, 8),
                seed_hint=(
                    f"Evening of Day {day}: {arc_theme} {name_b} checks in around {seed_b}, "
                    "referencing what happened earlier in the week."
                ),
                topic=f"day{day}_evening_talk",
            )
        )
        idx += 1

        # 7. Bedtime / sleep onset (advances overnight into Day + 1)
        sleep_time = day_start.replace(hour=22, minute=rng.randint(30, 55))
        beats.append(
            LifeBeat(
                beat_index=idx,
                day_index=day,
                phase="sleep",
                at_iso=sleep_time.isoformat(),
                target="both",
                turns=1,
                seed_hint=f"Late night on Day {day}: winding down, saying goodnight, and heading to sleep.",
                topic=f"day{day}_bedtime",
            )
        )
        idx += 1

    return beats
