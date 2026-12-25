"""Authoritative Simulacra decision contract and GBNF grammar generator."""

from __future__ import annotations

from typing import Dict, FrozenSet, Tuple

ALLOWED_DECISION_KEYS: FrozenSet[str] = frozenset(
    {
        "id",
        "character_id",
        "action",
        "outcome",
        "reply",
        "body_check",
        "appraisal",
        "experience",
        "activity",
        "behavior",
        "goal_events",
        "motivation_events",
        "plans",
        "learning",
        "remember",
        "dialect",
        "dream",
        "notebook",
        "need_deferral",
        "presentation",
        "focus",
    }
)

VALID_APPRAISAL_KEYS: FrozenSet[str] = frozenset(
    {"interest", "attraction", "disgust", "unease", "uncertainty"}
)
VALID_ACTIVITY_OPS: FrozenSet[str] = frozenset(
    {"start", "complete", "extend", "interrupt", "resume"}
)
VALID_REMEMBER_KINDS: FrozenSet[str] = frozenset({"detailed", "footnote", "dream"})
VALID_PRESSING_NEEDS: Tuple[str, ...] = ("sleep_debt", "hunger", "fatigue")
VALID_BEHAVIOR_CHOICES: FrozenSet[str] = frozenset(
    {"select", "continue", "interrupt", "refuse", "defer", "withdraw", "propose", "inactive"}
)

VALID_GOAL_FIELDS: FrozenSet[str] = frozenset(
    {"progress", "motivation", "objective", "commitment", "status", "horizon"}
)
VALID_GOAL_STATUSES: FrozenSet[str] = frozenset(
    {"blocked", "abandoned", "dormant", "active", "completed"}
)
VALID_GOAL_CHOICES: FrozenSet[str] = frozenset({"prevented", "passed", "pursued"})
VALID_MOTIVATION_FIELDS: FrozenSet[str] = frozenset({"strength", "status", "reason"})
VALID_MOTIVATION_STATUSES: FrozenSet[str] = frozenset({"dormant", "active", "abandoned"})

# Mirrors Simulacra scripts/golem_loop_modules/lifecycle.py BODY_STIMULUS_FIELDS.
BODY_STIMULUS_FIELDS: FrozenSet[str] = frozenset(
    {
        "food_intake",
        "exertion",
        "physical_pain",
        "pain",
        "emotional_distress",
        "cold_exposure",
        "heat_exposure",
        "noise_exposure",
        "bright_light_exposure",
        "threat_level",
        "social_pressure",
        "physical_pleasure",
        "social_comfort",
        "playful_stimulation",
        "visceral_comfort",
        "sexual_pleasure",
        "sexual_arousal",
        "tactile_contact",
        "thermal_contact",
        "musculoskeletal_soreness",
        "ocular_fatigue",
        "headache",
        "somatic_map",
        "emotions",
    }
)

# Mirrors Simulacra scripts/golem_somatic.py REGION_ZONE (76 anatomical regions).
REGION_ZONE: Dict[str, str] = {
    "scalp": "Z1_Cranial_Ocular",
    "head": "Z1_Cranial_Ocular",
    "face": "Z1_Cranial_Ocular",
    "forehead": "Z1_Cranial_Ocular",
    "temple": "Z1_Cranial_Ocular",
    "brow": "Z1_Cranial_Ocular",
    "eyelid": "Z1_Cranial_Ocular",
    "eye": "Z1_Cranial_Ocular",
    "ear": "Z1_Cranial_Ocular",
    "nose": "Z1_Cranial_Ocular",
    "cheek": "Z1_Cranial_Ocular",
    "jaw": "Z1_Cranial_Ocular",
    "mouth": "Z1_Cranial_Ocular",
    "lip": "Z1_Cranial_Ocular",
    "tongue": "Z1_Cranial_Ocular",
    "teeth": "Z1_Cranial_Ocular",
    "neck": "Z2_Vocal_Cervical",
    "nape": "Z2_Vocal_Cervical",
    "throat": "Z2_Vocal_Cervical",
    "larynx": "Z2_Vocal_Cervical",
    "chest": "Z3_Thoracic_Respiratory",
    "breast": "Z3_Thoracic_Respiratory",
    "nipple": "Z3_Thoracic_Respiratory",
    "areola": "Z3_Thoracic_Respiratory",
    "sternum": "Z3_Thoracic_Respiratory",
    "collarbone": "Z3_Thoracic_Respiratory",
    "ribs": "Z3_Thoracic_Respiratory",
    "lungs": "Z3_Thoracic_Respiratory",
    "heart": "Z3_Thoracic_Respiratory",
    "diaphragm": "Z3_Thoracic_Respiratory",
    "shoulder_blade": "Z3_Thoracic_Respiratory",
    "upper_back": "Z3_Thoracic_Respiratory",
    "back": "Z3_Thoracic_Respiratory",
    "abdomen": "Z4_Abdominal_Visceral",
    "lower_abdomen": "Z4_Abdominal_Visceral",
    "stomach": "Z4_Abdominal_Visceral",
    "gut": "Z4_Abdominal_Visceral",
    "solar_plexus": "Z4_Abdominal_Visceral",
    "flank": "Z4_Abdominal_Visceral",
    "lower_back": "Z4_Abdominal_Visceral",
    "pelvis": "Z5_Pelvic_Kinesthetic",
    "hip": "Z5_Pelvic_Kinesthetic",
    "groin": "Z5_Pelvic_Kinesthetic",
    "genitals": "Z5_Pelvic_Kinesthetic",
    "pelvic_floor": "Z5_Pelvic_Kinesthetic",
    "perineum": "Z5_Pelvic_Kinesthetic",
    "clitoris": "Z5_Pelvic_Kinesthetic",
    "labia": "Z5_Pelvic_Kinesthetic",
    "vagina": "Z5_Pelvic_Kinesthetic",
    "penis": "Z5_Pelvic_Kinesthetic",
    "scrotum": "Z5_Pelvic_Kinesthetic",
    "bladder": "Z5_Pelvic_Kinesthetic",
    "buttock": "Z5_Pelvic_Kinesthetic",
    "tailbone": "Z5_Pelvic_Kinesthetic",
    "shoulder": "Z6_Peripheral_Grounding",
    "upper_arm": "Z6_Peripheral_Grounding",
    "elbow": "Z6_Peripheral_Grounding",
    "forearm": "Z6_Peripheral_Grounding",
    "wrist": "Z6_Peripheral_Grounding",
    "hand": "Z6_Peripheral_Grounding",
    "palm": "Z6_Peripheral_Grounding",
    "knuckle": "Z6_Peripheral_Grounding",
    "fingertip": "Z6_Peripheral_Grounding",
    "finger": "Z6_Peripheral_Grounding",
    "thumb": "Z6_Peripheral_Grounding",
    "thigh": "Z6_Peripheral_Grounding",
    "inner_thigh": "Z6_Peripheral_Grounding",
    "knee": "Z6_Peripheral_Grounding",
    "shin": "Z6_Peripheral_Grounding",
    "calf": "Z6_Peripheral_Grounding",
    "ankle": "Z6_Peripheral_Grounding",
    "foot": "Z6_Peripheral_Grounding",
    "arch": "Z6_Peripheral_Grounding",
    "heel": "Z6_Peripheral_Grounding",
    "sole": "Z6_Peripheral_Grounding",
    "toe": "Z6_Peripheral_Grounding",
}

UNPREFIXED_ONLY_LOCATIONS: FrozenSet[str] = frozenset({"skin", "whole_body"})

# Mirrors Simulacra scripts/golem_loop_modules/lifecycle.py SYSTEM_TERMS.
SYSTEM_TERMS: Tuple[str, ...] = (
    "polyvagal",
    "ventral_grounded",
    "sympathetic_mobilized",
    "dorsal_freeze",
    "dissociated_tunnel",
    "defensive_active",
    "generative_active",
    "bypassed_reactive",
    "arbitrated",
    "mask_fracture",
    "mask_strain",
    "cognitive_regime",
    "constrained_deliberative",
    "pressure_band",
    "autonomic_surge",
    "internal_friction",
    "salience",
    "somatic_map",
    "priority_arbitration",
    "subconscious_visceral_truth",
    "conscious_rationalization",
    "sensory_tunneling",
    "defense_posture",
    "relational_momentum",
    "psychosomatic",
)

# Mirrors Simulacra scripts/golem_voice.py GOLEM_TELEMETRY_BLEED (including the 7 regulatory hormones).
TELEMETRY_BLEED_TERMS: Tuple[str, ...] = (
    "adrenaline",
    "arousal level",
    "autonomic",
    "cognitive regime",
    "constrained deliberative",
    "constrained_deliberative",
    "cortisol",
    "dopamine",
    "endocrine",
    "endorphins",
    "energy expenditure",
    "melatonin",
    "musculoskeletal",
    "ocular fatigue",
    "ocular strain",
    "oxytocin",
    "peripheral perfusion",
    "playful stimulation",
    "polyvagal",
    "postural bracing",
    "pressure band",
    "pressure_band",
    "priority arbitration",
    "psychosomatic",
    "register shift",
    "salience score",
    "serotonin",
    "sleep debt",
    "social comfort",
    "somatic",
    "vasopressin",
    "visceral comfort",
)


def is_valid_somatic_location(location: str) -> bool:
    """Returns True if location is a valid Simulacra somatic_map key."""
    if not isinstance(location, str) or not location:
        return False
    if location in UNPREFIXED_ONLY_LOCATIONS:
        return True
    if location in REGION_ZONE:
        return True
    if location.startswith("left_"):
        base = location[len("left_") :]
        return base in REGION_ZONE
    if location.startswith("right_"):
        base = location[len("right_") :]
        return base in REGION_ZONE
    return False


def render_golem_decision_gbnf() -> str:
    """Renders the canonical GBNF grammar for llama.cpp constrained Simulacra decisions.

    Kept byte-for-byte identical to SimulacraRust/crates/icarus-host/gbnf/golem_decision.gbnf.
    """
    from pathlib import Path

    gbnf_path = Path(__file__).resolve().parent / "gbnf" / "golem_decision.gbnf"
    return gbnf_path.read_text(encoding="utf-8")
