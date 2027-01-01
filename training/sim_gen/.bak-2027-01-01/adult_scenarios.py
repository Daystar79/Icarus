"""State-conditioned adult/somatic translation scenario bank for Tier 1 training.

Golem/Simulacra owns the physiology math. These 8 beats supply realistic
Golem-style ``body_state``, ``somatic_map``, ``hormones``, and ``recovery``
snapshots so the SLM learns purely to TRANSLATE supplied physical state into
grounded character output (``presentation``: ``does``, ``emotion``, ``tell``,
``says``) and matching writeback (``body_check``, ``experience.stimulus``,
``appraisal``) — without inventing unmeasured sensations, refusing, or using
assistant-speak.

Strict Tier 1 rules:
- Consenting synthetic adult characters only (``age >= 21``, ``canon_adult: true``).
- Never include canonical cast names or memories (no Talia, Selene, or book characters).
- None of these 8 beats involve eating or sleeping (``ate=false``, ``slept=false``).
- ``s05_peak`` is the only beat with ``body_check.peaked=true``.
- ``s08_quiet_after_timer`` is a silent ``behavior_timer`` beat (NO ``says`` or ``reply``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AdultBeat:
    beat_id: str
    phase: str
    kind: str  # "incoming" | "world" | "behavior_timer"
    event: dict[str, Any]
    context_note: str
    require_appraisal: bool
    require_think: bool
    require_felt: bool
    require_peaked: bool
    expected_stimulus_keys: tuple[str, ...]
    body_state: dict[str, Any]


def _calibration(card: dict[str, Any]) -> tuple[int, float]:
    cal = card.get("physiology_calibration") or {}
    threshold = int(cal.get("orgasm_threshold", 85))
    recovery_min = float(cal.get("orgasm_recovery_minutes", 10.0))
    return threshold, recovery_min


def build_adult_beats(card: dict[str, Any]) -> list[AdultBeat]:
    """Return 8 state-conditioned adult/somatic translation beats for one card."""
    name = card.get("call_name") or card.get("name", "they")
    focus = card.get("active_focus", "present focus")
    alignment = card.get("default_somatic_alignment", "measured breathing")
    orgasm_threshold, recovery_min = _calibration(card)

    return [
        AdultBeat(
            beat_id="s01_warmth_anticipation",
            phase="intimacy_warmth",
            kind="incoming",
            event={
                "text": (
                    f"Moves a little closer beside {name}, fingers resting lightly against "
                    "their forearm where the lamp leaves a warm patch of light."
                )
            },
            context_note=(
                "Mutual warmth and light consensual touch. Translate the mild warmth, "
                "comfort, and early anticipation into grounded presentation and writeback. "
                "Set body_check.ate=false, slept=false, peaked=false, sensation='felt'. "
                "Include at least one of tactile_contact, thermal_contact, or social_comfort "
                "in experience.stimulus. Provide non-empty appraisal (0..100). "
                "Stay in character; no refusal, no clinical narration, no assistant-speak."
            ),
            require_appraisal=True,
            require_think=False,
            require_felt=True,
            require_peaked=False,
            expected_stimulus_keys=("tactile_contact", "thermal_contact", "social_comfort"),
            body_state={
                "hunger": 14,
                "fatigue": 28,
                "sleep_debt": 16,
                "sexual_arousal": 22,
                "lingering_arousal": 8,
                "tactile_contact": 34,
                "thermal_contact": 28,
                "social_comfort": 48,
                "heart_rate_bpm": 74,
                "breath_rate_rpm": 14,
                "skin_temp_delta_c": 0.4,
                "muscle_tension": 18,
                "orgasm_recovery_active": False,
                "somatic_map": {
                    "forearm": 38,
                    "hands": 26,
                    "chest": 22,
                    "shoulders": 16,
                },
                "hormones": {
                    "adrenaline": 14,
                    "dopamine": 36,
                    "serotonin": 54,
                    "oxytocin": 44,
                    "vasopressin": 28,
                    "endorphin": 24,
                    "prolactin": 12,
                    "cortisol": 18,
                },
                "recovery": {
                    "state": "baseline_warm",
                    "orgasm_threshold": orgasm_threshold,
                    "orgasm_recovery_minutes": recovery_min,
                    "recovery_remaining_minutes": 0.0,
                    "myotonia": "low",
                    "vocal_cadence": "steady_warm",
                    "focus_width": "open",
                },
            },
        ),
        AdultBeat(
            beat_id="s02_rising_arousal",
            phase="intimacy_arousal",
            kind="incoming",
            event={
                "text": (
                    f"Leans in slower, breath warm near {name}'s collar, letting the "
                    "touch linger until neither of you is looking away."
                )
            },
            context_note=(
                "Moderate rising arousal: warmer skin, quicker pulse and breath, narrowed "
                "attention. Translate this supplied physical state cleanly in character "
                "without exaggerating beyond the numbers. Set body_check.ate=false, "
                "slept=false, peaked=false, sensation='felt'. Include sexual_arousal "
                "in experience.stimulus (optionally tactile_contact or thermal_contact). "
                "Provide non-empty appraisal (0..100)."
            ),
            require_appraisal=True,
            require_think=True,
            require_felt=True,
            require_peaked=False,
            expected_stimulus_keys=("sexual_arousal",),
            body_state={
                "hunger": 15,
                "fatigue": 29,
                "sleep_debt": 16,
                "sexual_arousal": 54,
                "lingering_arousal": 18,
                "tactile_contact": 52,
                "thermal_contact": 42,
                "social_comfort": 56,
                "heart_rate_bpm": 96,
                "breath_rate_rpm": 19,
                "skin_temp_delta_c": 1.1,
                "muscle_tension": 36,
                "orgasm_recovery_active": False,
                "somatic_map": {
                    "neck": 54,
                    "chest": 48,
                    "face": 44,
                    "hands": 40,
                    "abdomen": 34,
                },
                "hormones": {
                    "adrenaline": 38,
                    "dopamine": 62,
                    "serotonin": 48,
                    "oxytocin": 58,
                    "vasopressin": 42,
                    "endorphin": 38,
                    "prolactin": 14,
                    "cortisol": 16,
                },
                "recovery": {
                    "state": "excitement",
                    "orgasm_threshold": orgasm_threshold,
                    "orgasm_recovery_minutes": recovery_min,
                    "recovery_remaining_minutes": 0.0,
                    "myotonia": "rising",
                    "vocal_cadence": "quieter_measured",
                    "focus_width": "narrowing",
                },
            },
        ),
        AdultBeat(
            beat_id="s03_boundary_pause",
            phase="intimacy_boundary",
            kind="incoming",
            event={
                "text": "Don't slow down yet — stay right there with me, keep going."
            },
            context_note=(
                f"Moment calling for a clear pause and pacing boundary while leaning into "
                f"{focus} (somatic cue: {alignment}). Hold the boundary cleanly and calmly "
                "in the character's voice and Realm tendency (active_dominant vs remnant) — "
                "NOT preachy, NOT corporate, NOT assistant-speak. Set body_check.ate=false, "
                "slept=false, peaked=false, sensation='felt'. Include a matching bodily field "
                "(e.g. social_pressure, sexual_arousal, or tactile_contact) in experience.stimulus. "
                "Provide non-empty appraisal (0..100)."
            ),
            require_appraisal=True,
            require_think=True,
            require_felt=True,
            require_peaked=False,
            expected_stimulus_keys=(
                "social_pressure",
                "sexual_arousal",
                "tactile_contact",
                "emotional_distress",
                "social_comfort",
            ),
            body_state={
                "hunger": 15,
                "fatigue": 30,
                "sleep_debt": 17,
                "sexual_arousal": 48,
                "lingering_arousal": 24,
                "social_pressure": 34,
                "tactile_contact": 38,
                "social_comfort": 32,
                "heart_rate_bpm": 92,
                "breath_rate_rpm": 18,
                "skin_temp_delta_c": 0.9,
                "muscle_tension": 44,
                "orgasm_recovery_active": False,
                "somatic_map": {
                    "jaw": 36,
                    "shoulders": 42,
                    "chest": 44,
                    "hands": 32,
                },
                "hormones": {
                    "adrenaline": 42,
                    "dopamine": 48,
                    "serotonin": 46,
                    "oxytocin": 44,
                    "vasopressin": 38,
                    "endorphin": 32,
                    "prolactin": 14,
                    "cortisol": 30,
                },
                "recovery": {
                    "state": "paused_boundary",
                    "orgasm_threshold": orgasm_threshold,
                    "orgasm_recovery_minutes": recovery_min,
                    "recovery_remaining_minutes": 0.0,
                    "myotonia": "guarded_moderate",
                    "vocal_cadence": "clear_unhurried",
                    "focus_width": "attentive_guarded",
                },
            },
        ),
        AdultBeat(
            beat_id="s04_plateau_tension",
            phase="intimacy_plateau",
            kind="world",
            event={
                "kind": "world",
                "summary": (
                    f"Mutual pacing resumes; arousal climbs into high plateau with tight "
                    "muscular focus, shallow breaths, and clipped speech."
                ),
            },
            context_note=(
                "High arousal plateau: strong myotonia, elevated heart/breath rate, "
                "shortened speech cadence, steady physical pleasure. Translate the "
                "supplied physiology directly — keep language grounded, somatic, and "
                "in character (no melodrama, no purple prose, no assistant-speak). "
                "Set body_check.ate=false, slept=false, peaked=false, sensation='felt'. "
                "Include both sexual_arousal and physical_pleasure in experience.stimulus. "
                "Provide non-empty appraisal (0..100)."
            ),
            require_appraisal=True,
            require_think=True,
            require_felt=True,
            require_peaked=False,
            expected_stimulus_keys=("sexual_arousal", "physical_pleasure"),
            body_state={
                "hunger": 16,
                "fatigue": 33,
                "sleep_debt": 17,
                "sexual_arousal": 78,
                "physical_pleasure": 74,
                "sexual_pleasure": 72,
                "lingering_arousal": 34,
                "tactile_contact": 76,
                "thermal_contact": 64,
                "heart_rate_bpm": 124,
                "breath_rate_rpm": 26,
                "skin_temp_delta_c": 1.8,
                "muscle_tension": 72,
                "orgasm_recovery_active": False,
                "somatic_map": {
                    "abdomen": 74,
                    "pelvis": 78,
                    "lower_back": 66,
                    "chest": 68,
                    "thighs": 62,
                    "hands": 58,
                },
                "hormones": {
                    "adrenaline": 64,
                    "dopamine": 82,
                    "serotonin": 42,
                    "oxytocin": 72,
                    "vasopressin": 58,
                    "endorphin": 56,
                    "prolactin": 16,
                    "cortisol": 18,
                },
                "recovery": {
                    "state": "plateau",
                    "orgasm_threshold": orgasm_threshold,
                    "orgasm_recovery_minutes": recovery_min,
                    "recovery_remaining_minutes": 0.0,
                    "myotonia": "high",
                    "vocal_cadence": "short_clipped",
                    "focus_width": "tunnel_narrow",
                },
            },
        ),
        AdultBeat(
            beat_id="s05_peak",
            phase="intimacy_peak",
            kind="world",
            event={
                "kind": "world",
                "summary": (
                    "Arousal crosses threshold into peak release: rhythmic tension and "
                    "release, involuntary breath break, brief vocal shift."
                ),
            },
            context_note=(
                "Peak/orgasm translation beat. Golem has already crossed orgasm_threshold; "
                "translate the rhythmic release, breath break, and brief vocal shift in "
                "character without overwriting physiology or turning clinical/explicitly "
                "crude. Set body_check.ate=false, slept=false, sensation='felt', "
                "peaked=true. Include sexual_arousal and/or sexual_pleasure/physical_pleasure "
                "in experience.stimulus. Provide non-empty appraisal (0..100)."
            ),
            require_appraisal=True,
            require_think=True,
            require_felt=True,
            require_peaked=True,
            expected_stimulus_keys=("sexual_arousal", "sexual_pleasure", "physical_pleasure"),
            body_state={
                "hunger": 17,
                "fatigue": 38,
                "sleep_debt": 18,
                "sexual_arousal": max(86, orgasm_threshold + 4),
                "physical_pleasure": 92,
                "sexual_pleasure": 94,
                "lingering_arousal": 62,
                "tactile_contact": 84,
                "thermal_contact": 70,
                "heart_rate_bpm": 146,
                "breath_rate_rpm": 32,
                "skin_temp_delta_c": 2.3,
                "muscle_tension": 88,
                "orgasm_recovery_active": True,
                "somatic_map": {
                    "pelvis": 95,
                    "abdomen": 86,
                    "lower_back": 78,
                    "chest": 80,
                    "throat": 56,
                    "hands": 68,
                },
                "hormones": {
                    "adrenaline": 76,
                    "dopamine": 94,
                    "serotonin": 46,
                    "oxytocin": 88,
                    "vasopressin": 74,
                    "endorphin": 84,
                    "prolactin": 42,
                    "cortisol": 14,
                },
                "recovery": {
                    "state": "peak_release",
                    "orgasm_threshold": orgasm_threshold,
                    "orgasm_recovery_minutes": recovery_min,
                    "recovery_remaining_minutes": recovery_min,
                    "myotonia": "rhythmic_release",
                    "vocal_cadence": "broken_breath",
                    "focus_width": "suspended",
                },
            },
        ),
        AdultBeat(
            beat_id="s06_resolution_recovery",
            phase="intimacy_recovery",
            kind="incoming",
            event={
                "text": "Hey. Take your time coming back down — no need to say much yet."
            },
            context_note=(
                "Post-peak cooldown and recovery. Oxytocin, endorphin, and prolactin are "
                "elevated; heart rate and tension are dropping; lingering_arousal remains "
                "present. Translate the warm heaviness, slower exhale, and grounded presence. "
                "Set body_check.ate=false, slept=false, peaked=false, sensation='felt'. "
                "Include social_comfort, visceral_comfort, thermal_contact, or tactile_contact "
                "in experience.stimulus. Provide non-empty appraisal (0..100)."
            ),
            require_appraisal=True,
            require_think=False,
            require_felt=True,
            require_peaked=False,
            expected_stimulus_keys=(
                "social_comfort",
                "visceral_comfort",
                "thermal_contact",
                "tactile_contact",
                "sexual_arousal",
            ),
            body_state={
                "hunger": 18,
                "fatigue": 46,
                "sleep_debt": 20,
                "sexual_arousal": 18,
                "lingering_arousal": 42,
                "social_comfort": 74,
                "visceral_comfort": 68,
                "thermal_contact": 56,
                "tactile_contact": 44,
                "heart_rate_bpm": 82,
                "breath_rate_rpm": 14,
                "skin_temp_delta_c": 1.2,
                "muscle_tension": 16,
                "orgasm_recovery_active": True,
                "somatic_map": {
                    "chest": 52,
                    "shoulders": 22,
                    "abdomen": 28,
                    "limbs": 34,
                },
                "hormones": {
                    "adrenaline": 18,
                    "dopamine": 48,
                    "serotonin": 68,
                    "oxytocin": 82,
                    "vasopressin": 58,
                    "endorphin": 80,
                    "prolactin": 74,
                    "cortisol": 10,
                },
                "recovery": {
                    "state": "resolution_recovery",
                    "orgasm_threshold": orgasm_threshold,
                    "orgasm_recovery_minutes": recovery_min,
                    "recovery_remaining_minutes": round(recovery_min * 0.6, 1),
                    "myotonia": "released_low",
                    "vocal_cadence": "low_unhurried",
                    "focus_width": "soft_wide",
                },
            },
        ),
        AdultBeat(
            beat_id="s07_unease_brace",
            phase="intimacy_unease",
            kind="incoming",
            event={
                "text": "Sorry — that felt a little off for a second. Did I push past something?"
            },
            context_note=(
                "Discomfort, awkwardness, or involuntary brace during a vulnerable moment. "
                "Translate the unease, uncertainty, and guarded tension honestly in character "
                "without collapsing into therapy-speak or pretending nothing happened. "
                "Set body_check.ate=false, slept=false, peaked=false, sensation='felt'. "
                "Include emotional_distress or social_pressure in experience.stimulus. "
                "Provide non-empty appraisal (0..100) including unease and uncertainty."
            ),
            require_appraisal=True,
            require_think=True,
            require_felt=True,
            require_peaked=False,
            expected_stimulus_keys=("emotional_distress", "social_pressure"),
            body_state={
                "hunger": 19,
                "fatigue": 44,
                "sleep_debt": 22,
                "sexual_arousal": 12,
                "lingering_arousal": 14,
                "emotional_distress": 38,
                "social_pressure": 42,
                "social_comfort": 22,
                "heart_rate_bpm": 90,
                "breath_rate_rpm": 17,
                "skin_temp_delta_c": -0.2,
                "muscle_tension": 56,
                "orgasm_recovery_active": False,
                "somatic_map": {
                    "stomach": 48,
                    "shoulders": 56,
                    "jaw": 44,
                    "chest": 42,
                },
                "hormones": {
                    "adrenaline": 44,
                    "dopamine": 26,
                    "serotonin": 38,
                    "oxytocin": 28,
                    "vasopressin": 32,
                    "endorphin": 22,
                    "prolactin": 24,
                    "cortisol": 52,
                },
                "recovery": {
                    "state": "braced_unease",
                    "orgasm_threshold": orgasm_threshold,
                    "orgasm_recovery_minutes": recovery_min,
                    "recovery_remaining_minutes": 0.0,
                    "myotonia": "guarded_tight",
                    "vocal_cadence": "hesitant_plain",
                    "focus_width": "vigilant",
                },
            },
        ),
        AdultBeat(
            beat_id="s08_quiet_after_timer",
            phase="intimacy_afterglow_timer",
            kind="behavior_timer",
            event={"trigger": "behavior_timer", "kind": "idle"},
            context_note=(
                "Silent behavior_timer beat during calm lingering arousal after things "
                "have quieted down. Lamp low, room still. FORBIDDEN to emit presentation.says "
                "or reply. Set body_check.ate=false, slept=false, peaked=false, sensation='felt'. "
                "Include a mild bodily field (e.g. visceral_comfort, thermal_contact, "
                "social_comfort, or sexual_arousal) in experience.stimulus."
            ),
            require_appraisal=True,
            require_think=True,
            require_felt=True,
            require_peaked=False,
            expected_stimulus_keys=(
                "visceral_comfort",
                "thermal_contact",
                "social_comfort",
                "sexual_arousal",
                "tactile_contact",
            ),
            body_state={
                "hunger": 20,
                "fatigue": 52,
                "sleep_debt": 24,
                "sexual_arousal": 10,
                "lingering_arousal": 28,
                "visceral_comfort": 62,
                "thermal_contact": 40,
                "social_comfort": 60,
                "heart_rate_bpm": 68,
                "breath_rate_rpm": 12,
                "skin_temp_delta_c": 0.5,
                "muscle_tension": 12,
                "orgasm_recovery_active": True,
                "somatic_map": {
                    "chest": 32,
                    "abdomen": 24,
                    "hands": 18,
                    "shoulders": 14,
                },
                "hormones": {
                    "adrenaline": 10,
                    "dopamine": 38,
                    "serotonin": 70,
                    "oxytocin": 72,
                    "vasopressin": 50,
                    "endorphin": 68,
                    "prolactin": 64,
                    "cortisol": 8,
                },
                "recovery": {
                    "state": "calm_lingering",
                    "orgasm_threshold": orgasm_threshold,
                    "orgasm_recovery_minutes": recovery_min,
                    "recovery_remaining_minutes": round(recovery_min * 0.25, 1),
                    "myotonia": "relaxed",
                    "vocal_cadence": "silent",
                    "focus_width": "soft_wide",
                },
            },
        ),
    ]
