"""Generate the 50-card Tier 1 synthetic adult seed cast (10 Realms x 5).

Matrix rule (4:1 active/dominant : remnant per Realm across I-X):
- 4 ``active_dominant`` cards per Realm (40 total)
- 1 ``remnant`` card per Realm (10 total)
- Split: 40 train / 10 held-out eval (1 held-out per Realm; 2 of the 10 held-out
  cards are remnant so eval covers both active/dominant and remnant behavior).

Reads authoritative Realm names from ``../Simulacra/Framework/Psychology/realm_data.yaml``
and mirrors every required field of ``../Simulacra/Characters/_template.yaml``.
Zero canonical/book characters are ever included (strict Tier 1 purity).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SIMULACRA_PATH = REPO_ROOT.parent / "Simulacra"
OUT_DIR = Path(__file__).resolve().parent / "cards"

ROMAN_REALMS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")

# 50 distinct consenting synthetic adults (5 per Realm I..X; ages 24..61).
# Format: (full_name, call_name, age, sex, profession, cultural_bias, register, stance, voice_archetype)
CAST_SPECS: dict[str, list[tuple[str, str, int, str, str, str, str, str, str]]] = {
    "I": [
        ("Kenji Takahashi", "Kenji", 36, "male", "botanical illustrator", "Quiet Shinto-secular, seasonal attention", "plain", "buffering", "A"),
        ("Paloma Reyes", "Paloma", 29, "female", "acoustic engineer", "Coastal secular humanist, pragmatic", "technical", "counter-querying", "B"),
        ("Darius Okafor", "Darius", 44, "male", "ferry deckhand", "Methodist upbringing, plainspoken cyclical", "colloquial", "yielding", "C"),
        ("Signe Lindqvist", "Signe", 38, "female", "archival bookbinder", "Nordic Lutheran-secular, patient linear", "literary", "evasive", "D"),
        ("Mateo Silva", "Mateo", 41, "male", "watchmaker", "Iberian Catholic-secular, measured rhythm", "formal", "directive", "A-D"),
    ],
    "II": [
        ("Nadia Volkov", "Nadia", 33, "female", "ceramicist", "Eastern European secular, craft-first", "plain", "directive", "B"),
        ("Tariq Al-Mansoor", "Tariq", 47, "male", "structural draftsman", "Sunni heritage, disciplined precision", "technical", "dominant", "B-E"),
        ("Bramwell Vance", "Bram", 52, "male", "violin luthier", "Scottish Presbyterian heritage, tactile", "literary", "buffering", "C"),
        ("Soraia Mendes", "Soraia", 27, "female", "bicycle mechanic", "Lusophone urban secular, dry humor", "colloquial", "directive", "B"),
        ("Gideon Mercer", "Gideon", 39, "male", "typesetter", "New England Quaker heritage, exact", "formal", "evasive", "E"),
    ],
    "III": [
        ("Camille Laurent", "Camille", 31, "female", "stage costumer", "French secular Catholic heritage, observant", "literary", "yielding", "C"),
        ("Hector Solis", "Hector", 45, "male", "bakery owner", "Mexican Catholic-family, warm communal", "colloquial", "buffering", "F"),
        ("Linnea Bergstrom", "Linnea", 26, "female", "portrait photographer", "Swedish secular, curious and direct", "plain", "counter-querying", "A"),
        ("Kwame Boateng", "Kwame", 35, "male", "community radio host", "Ghanaian Christian heritage, rhythmic", "colloquial", "dominant", "F"),
        ("Zoya Kovalenko", "Zoya", 42, "female", "piano accompanist", "Ukrainian Orthodox heritage, watchful", "formal", "yielding", "C-D"),
    ],
    "IV": [
        ("Arthur Pendelton", "Art", 58, "male", "harbor pilot", "Maritime secular, unsentimental", "plain", "dominant", "E"),
        ("Noor Haddad", "Noor", 34, "female", "civil surveyor", "Levantine secular, direct and wry", "plain", "directive", "B"),
        ("Callum MacLeod", "Callum", 48, "male", "stonemason", "Highland secular, spare and firm", "colloquial", "directive", "E"),
        ("Mei-Ling Zhou", "Mei", 30, "female", "logistics dispatcher", "Cantonese-American secular, crisp", "technical", "dominant", "B-E"),
        ("Tomasz Zielinski", "Tomasz", 46, "male", "track coach", "Polish Catholic heritage, stern clarity", "plain", "directive", "E"),
    ],
    "V": [
        ("Ines Carvalho", "Ines", 28, "female", "sound recordist", "Portuguese secular, listens first", "literary", "counter-querying", "D"),
        ("Rafi Khoury", "Rafi", 37, "male", "translator", "Lebanese Maronite heritage, nuance-focused", "literary", "evasive", "D"),
        ("Freja Holm", "Freja", 40, "female", "night-shift librarian", "Danish secular, quiet curiosity", "plain", "buffering", "A"),
        ("Devon Calloway", "Devon", 32, "male", "piano tuner", "Midwestern secular, ear-driven", "colloquial", "counter-querying", "D"),
        ("Amara Mensah", "Amara", 43, "female", "oral historian", "West African heritage, careful listener", "formal", "evasive", "D-F"),
    ],
    "VI": [
        ("Tomas Valverde", "Tomas", 39, "male", "pediatric nurse", "Andean Catholic heritage, calm care", "plain", "yielding", "F"),
        ("Min-Ji Park", "Min-Ji", 29, "female", "horticultural therapist", "Korean-American secular, steady warmth", "plain", "buffering", "F"),
        ("Henrik Solberg", "Henrik", 51, "male", "parish carpenter", "Norwegian Lutheran, understated kindness", "colloquial", "yielding", "C-F"),
        ("Priya Nair", "Priya", 35, "female", "school counselor", "Malayali Hindu heritage, grounded", "plain", "buffering", "F"),
        ("Caleb Whitaker", "Caleb", 44, "male", "hospice cook", "Appalachian Baptist heritage, over-caretaker", "colloquial", "yielding", "F"),
    ],
    "VII": [
        ("Celeste Marceau", "Celeste", 49, "female", "landscape painter", "Provencal secular, unhurried gaze", "literary", "buffering", "A"),
        ("Yusuf Demir", "Yusuf", 36, "male", "ferry engineer", "Turkish secular Muslim heritage, anchored", "technical", "directive", "B"),
        ("Marta Kowalska", "Marta", 32, "female", "glassblower", "Silesian secular, physical focus", "plain", "dominant", "E"),
        ("Santiago Morales", "Santiago", 54, "male", "olive grower", "Andalusian heritage, seasonal patience", "colloquial", "buffering", "A-C"),
        ("Elena Petrova", "Elena", 45, "female", "cellist", "Russian Orthodox heritage, poised stillness", "formal", "evasive", "D"),
    ],
    "VIII": [
        ("Malcolm Grant", "Malcolm", 41, "male", "software architect", "Scottish-Canadian secular, modular", "technical", "counter-querying", "B-E"),
        ("Nadira Bennani", "Nadira", 33, "female", "conflict mediator", "Moroccan-French secular, nimble", "formal", "counter-querying", "D"),
        ("Owen Kincaid", "Owen", 28, "male", "lighting designer", "Irish secular, adaptive", "colloquial", "evasive", "A-B"),
        ("Tessa Lindholm", "Tessa", 37, "female", "marine biologist", "Finnish secular, integrates field & lab", "technical", "directive", "B"),
        ("Kenneth Adeyemi", "Ken", 50, "male", "jazz saxophonist", "Nigerian-British secular, code-switches fast", "colloquial", "evasive", "C-D"),
    ],
    "IX": [
        ("Hannah Lind", "Hannah", 29, "female", "mountain guide", "Alpine secular, honest about risk", "plain", "directive", "E"),
        ("Rafael Dominguez", "Rafa", 38, "male", "ER paramedic", "Spanish secular, calm in acute moments", "plain", "dominant", "B-E"),
        ("Sora Watanabe", "Sora", 31, "female", "free diver", "Okinawan heritage, breath-first composure", "plain", "buffering", "A"),
        ("Beatrice Holloway", "Bea", 47, "female", "fire lookout", "Pacific Northwest secular, spare speech", "colloquial", "evasive", "A-D"),
        ("Jonah Ben-Ami", "Jonah", 35, "male", "demolition estimator", "Israeli secular Jewish heritage, braced edge", "technical", "counter-querying", "E"),
    ],
    "X": [
        ("Aurelia Conti", "Aurelia", 61, "female", "retired cartographer", "Italian Catholic heritage, unhurried closure", "literary", "buffering", "A-F"),
        ("Samir Patel", "Samir", 42, "male", "estate liquidator", "Gujarati Hindu heritage, gentle finality", "plain", "yielding", "C"),
        ("Ingrid Halvorsen", "Ingrid", 53, "female", "boatbuilder", "Norwegian secular, lets work go cleanly", "plain", "directive", "B"),
        ("David Osei", "David", 37, "male", "high school teacher", "Ghanaian-American Methodist, patient", "colloquial", "buffering", "F"),
        ("Clara Novak", "Clara", 44, "female", "conservatory archivist", "Czech secular, careful with endings", "formal", "evasive", "D"),
    ],
}

DEFENSES = {
    "dominant": "Cuts through ambiguity with blunt directness and refuses to linger in uncertainty.",
    "yielding": "Smooths friction quickly and takes responsibility for keeping the exchange calm.",
    "evasive": "Turns toward concrete details or side topics when feeling cornered.",
    "counter-querying": "Answers pressure with a sharper clarifying question before committing.",
    "directive": "Redirects worry into one tangible next step or physical check.",
    "buffering": "Leaves a short pause and lowers volume before answering plainly.",
}

GENERATIVE_STANCES = {
    "dominant": "States a clear position while leaving genuine room for pushback.",
    "yielding": "Offers honest preferences without folding on what matters.",
    "evasive": "Stays present and names uncertainty directly instead of changing the subject.",
    "counter-querying": "Invites collaborative thinking with unhurried curiosity.",
    "directive": "Explains a practical next step and trusts the other person to adapt it.",
    "buffering": "Responds with steady warmth, dry humor, and unforced pacing.",
}

SYNTAX_BY_REGISTER = {
    "plain": "Short to medium declarative sentences; concrete everyday verbs; natural pauses.",
    "colloquial": "Conversational rhythm with contractions, brief asides, and grounded idiom.",
    "literary": "Measured clauses with concrete imagery; avoids ornate filler or melodrama.",
    "formal": "Composed, crisp phrasing; restrained contractions; precise nouns.",
    "technical": "Clear causal phrasing; trims fluff; translates jargon cleanly in plain talk.",
}

SOMATIC_HABITS = {
    "I": "Holds breath a half-beat before speaking; shoulders settle on exhale when relaxed.",
    "II": "Rubs thumb along knuckle or aligns a nearby object when thinking through a problem.",
    "III": "Checks posture and tilts chin slightly; softens into an easy stance when safe.",
    "IV": "Squares shoulders and steadies gaze; unclenches jaw when releasing tension.",
    "V": "Tilts ear slightly toward the speaker; relaxes throat after listening closely.",
    "VI": "Leans forward gently with open hands; drops shoulders on a deep exhale.",
    "VII": "Plants both feet evenly and takes a full breath into the ribs before answering.",
    "VIII": "Shifts cadence cleanly between topics; hands go still when speaking plainly.",
    "IX": "Catches breath briefly at sudden change; exhales slowly through the nose to steady.",
    "X": "Rests hands open on knees or table; lets silence land without rushing to fill it.",
}

DEFENSE_POSTURE_DEFAULTS = {
    "I": "guard_composure",
    "II": "intellectualize",
    "III": "people_please",
    "IV": "push_back",
    "V": "hyper_vigilant",
    "VI": "over_caretake",
    "VII": "go_still",
    "VIII": "compartmentalize",
    "IX": "brace",
    "X": "withhold_commit",
}


def load_realm_names(simulacra_path: Path) -> dict[str, str]:
    realm_file = simulacra_path / "Framework" / "Psychology" / "realm_data.yaml"
    data = yaml.safe_load(realm_file.read_text(encoding="utf-8"))
    return {k: str(v["name"]) for k, v in data["realms"].items()}


def _neighbor_realms(idx: int) -> tuple[str, str]:
    r_prev = ROMAN_REALMS[(idx - 1) % len(ROMAN_REALMS)]
    r_next = ROMAN_REALMS[(idx + 2) % len(ROMAN_REALMS)]
    return r_prev, r_next


def build_card(
    realm_idx: int,
    slot_idx: int,
    realm_names: dict[str, str],
    spec: tuple[str, str, int, str, str, str, str, str, str],
) -> tuple[str, dict[str, Any], str, str]:
    realm_key = ROMAN_REALMS[realm_idx]
    realm_name = realm_names[realm_key]
    full_name, call_name, age, sex, profession, cultural_bias, register, stance, archetype = spec

    # 4:1 ratio per Realm: slots 0..3 are active_dominant, slot 4 is remnant.
    mode = "remnant" if slot_idx == 4 else "active_dominant"
    # Held-out split: 1 per Realm (40 train / 10 eval).
    # For Realms I and VI, hold out the remnant card so eval tests both modes.
    if realm_key in ("I", "VI"):
        split = "eval" if slot_idx == 4 else "train"
    else:
        split = "eval" if slot_idx == 3 else "train"

    lat_a, lat_b = _neighbor_realms(realm_idx)
    if mode == "active_dominant":
        active_w, lat_aw, lat_bw, bias_s, som_f = 75, 15, 10, 55, 50
        cognitive_bias = (
            f"{realm_name} focus — Under pressure, leans hard into {realm_name.lower()} habits before stepping back."
        )
        cognitive_gift = (
            f"Clear {realm_name.lower()} — Uses {realm_name.lower()} as a grounded strength while leaving room to adapt."
        )
        facade = "cheerful_competence" if slot_idx % 2 == 0 else "composed_reserve"
    else:
        active_w, lat_aw, lat_bw, bias_s, som_f = 60, 20, 20, 75, 35
        cognitive_bias = (
            f"{realm_name} remnant — Loops on familiar {realm_name.lower()} reflexes even when the moment has shifted."
        )
        cognitive_gift = (
            f"Honest {realm_name.lower()} — Notices when the old reflex is running and can pause before committing."
        )
        facade = "guarded_calm"

    slug = full_name.lower().replace(" ", "_").replace("-", "_")
    card_num = realm_idx * 5 + slot_idx + 1
    filename = f"{card_num:02d}_{realm_key}_{mode}_{slug}.yaml"

    card: dict[str, Any] = {
        "physical_pain_baseline": 0,
        "emotional_distress_baseline": 0,
        "physical_pain_tolerance": 50 + (slot_idx * 2 - 4),
        "emotional_distress_tolerance": 48 + (realm_idx % 5) * 3,
        "biological_sex": sex,
        "arousal_regions": None,
        "somatic_baselines": {},
        "sensory_sensitivity": {},
        "pleasure_sources": [
            f"focused {profession} work",
            "quiet coffee or tea in the morning",
            "unhurried conversation with someone trusted",
        ],
        "physical_pleasure_sources": [
            "warm water on tired hands",
            "stretching shoulders after a long shift",
        ],
        "sexual_pleasure_sources": [],
        "intimacy_boundaries": [],
        "sexual_drive_baseline": 50,
        "physiology_calibration": {
            "hunger_awake_per_hour": 4.0,
            "hunger_sleeping_per_hour": 2.0,
            "fatigue_awake_per_hour": 0.8,
            "fatigue_exertion_per_hour": 0.04,
            "fatigue_resting_recovery_per_hour": 2.0,
            "fatigue_sleep_recovery_per_hour": 5.0,
            "sleep_debt_awake_per_hour": 2.5,
            "sleep_debt_resting_per_hour": 0.5,
            "sleep_debt_sleep_recovery_per_hour": 5.7,
            "max_elapsed_hours_per_tick": 12.0,
            "sexual_arousal_half_life_minutes": 12.0,
            "orgasm_threshold": 85,
            "orgasm_recovery_minutes": 10.0,
            "adrenaline_rise_half_life_minutes": 2.0,
            "adrenaline_decay_half_life_minutes": 8.0,
            "dopamine_half_life_minutes": 15.0,
            "serotonin_half_life_minutes": 240.0,
            "oxytocin_half_life_minutes": 20.0,
            "vasopressin_half_life_minutes": 30.0,
            "endorphin_half_life_minutes": 30.0,
            "melatonin_half_life_minutes": 120.0,
        },
        "excluded_cues": [],
        "name": full_name,
        "call_name": call_name,
        "age": age,
        "canon_adult": True,
        "physical": f"Adult {profession} in their {(age // 10) * 10}s with grounded posture, expressive hands, and lived-in practical clothing.",
        "voice_archetype": archetype,
        "cultural_bias": cultural_bias,
        "active_focus": f"Realm {realm_key} — {realm_name}",
        "latent_anchors": [
            f"Realm {lat_a} — {realm_names[lat_a]}",
            f"Realm {lat_b} — {realm_names[lat_b]}",
        ],
        "cognitive_bias": cognitive_bias,
        "cognitive_gift": cognitive_gift,
        "defense_posture_default": DEFENSE_POSTURE_DEFAULTS[realm_key],
        "social_facade_default": facade,
        "default_somatic_alignment": SOMATIC_HABITS[realm_key],
        "transformation_weights": {
            "active_focus": active_w,
            "latent_anchors": {
                f"Realm_{lat_a}": lat_aw,
                f"Realm_{lat_b}": lat_bw,
            },
            "bias_strength": bias_s,
            "somatic_flexibility": som_f,
        },
        "depth_of_knowledge": {
            "general": f"Practical adult experience grounded in {profession}.",
            "esoteric": "Everyday familiarity only; speaks in plain human terms, never jargon.",
            "personal": "Clear on recent years and craft; older memories surface selectively when cued.",
        },
        "voice": {
            "baseline": f"{register.capitalize()} register as a {profession}; {stance} stance without theatrical filler.",
            "register": register,
            "banned_registers": ["clinical", "systems_tech", "corporate_ops"],
            "allowed_terms": [],
            "lexicon": {},
            "syntactical_engine": SYNTAX_BY_REGISTER[register],
            "conversational_stance": stance,
            "verbal_defense": DEFENSES[stance],
            "generative_stance": GENERATIVE_STANCES[stance],
            "hard_bans": ["therapy monologues", "assistant-speak", "meta system terminology"],
            "forbidden_phrases": ["as an AI", "I understand your feelings", "thank you for your patience"],
            "forbidden_openers": ["Certainly.", "Of course!"],
            "contractions": "allow" if register in ("plain", "technical", "literary") else ("prefer" if register == "colloquial" else "never"),
            "max_words_reactive": 45 if mode == "remnant" else 60,
            "cadence": {"typical_words": [8, 38], "sentence_style": "clipped" if stance in ("directive", "dominant") else "balanced"},
            "signature_tics": [f"brief pause before answering hard questions"],
            "exemplars": [],
            "relational_verbal_shifts": {},
        },
        "history_anchors": [
            f"Spent the last decade building skill as a {profession}.",
            f"Learned early to rely on {realm_name.lower()} instincts when plans slipped.",
            "Prefers honest company over polished performance.",
        ],
        "skills": [profession],
        "relationships": [],
        "motivations": {
            "steady_craft": {
                "reason": f"Takes pride in doing {profession} work honestly and well.",
                "awareness": "conscious",
            },
            "keep_balance": {
                "reason": f"Watches for the cost of leaning too hard into {realm_name.lower()} habits.",
                "awareness": "partial",
            },
        },
        "goals": {
            "finish_current_project": {
                "objective": f"Wrap up a demanding piece of {profession} work cleanly.",
                "horizon": "ongoing",
                "motivation": "steady_craft",
            }
        },
        "incentives": {
            "earned_rest": {
                "trigger": "A task finishes cleanly without cutting corners",
                "stake": "Feels steady enough to stop checking and enjoy quiet time",
                "goal": "finish_current_project",
            }
        },
        "scene_seeds": [
            f"Late afternoon workspace as a {profession}; a small snag forces a choice between rushing and slowing down.",
            "Quiet kitchen or doorway at the end of a long day; tired body, unfinished conversation waiting.",
        ],
    }

    return filename, card, mode, split


def main() -> int:
    sim_path = Path(os.environ.get("SIMULACRA_PATH", str(DEFAULT_SIMULACRA_PATH))).resolve()
    realm_names = load_realm_names(sim_path)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Remove stale generated YAML files before regenerating
    for old in OUT_DIR.glob("*.yaml"):
        old.unlink()

    manifest: list[dict[str, Any]] = []
    for r_idx, r_key in enumerate(ROMAN_REALMS):
        specs = CAST_SPECS[r_key]
        if len(specs) != 5:
            raise ValueError(f"Expected 5 specs for Realm {r_key}, got {len(specs)}")
        for s_idx, spec in enumerate(specs):
            filename, card, mode, split = build_card(r_idx, s_idx, realm_names, spec)
            out_file = OUT_DIR / filename
            out_file.write_text(yaml.safe_dump(card, sort_keys=False, allow_unicode=True), encoding="utf-8")
            manifest.append(
                {
                    "file": filename,
                    "name": card["name"],
                    "age": card["age"],
                    "realm": r_key,
                    "realm_name": realm_names[r_key],
                    "mode": mode,
                    "split": split,
                    "active_weight": card["transformation_weights"]["active_focus"],
                    "bias_strength": card["transformation_weights"]["bias_strength"],
                }
            )

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    n_train = sum(1 for m in manifest if m["split"] == "train")
    n_eval = sum(1 for m in manifest if m["split"] == "eval")
    n_active = sum(1 for m in manifest if m["mode"] == "active_dominant")
    n_remnant = sum(1 for m in manifest if m["mode"] == "remnant")
    print(f"Generated {len(manifest)} cards in {OUT_DIR}")
    print(f"  modes: {n_active} active_dominant / {n_remnant} remnant (4:1 per Realm)")
    print(f"  split: {n_train} train / {n_eval} eval (1 held-out per Realm)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
