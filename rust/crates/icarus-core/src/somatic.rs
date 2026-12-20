//! Authoritative somatic regions and body-stimulus fields for Simulacra.
//!
//! Mirrors `../Simulacra/scripts/golem_somatic.py` and `BODY_STIMULUS_FIELDS` in
//! `../Simulacra/scripts/golem_loop_modules/lifecycle.py`.

use serde_json::Value;

/// Bodily stimulus fields accepted inside `experience.stimulus`.
pub const BODY_STIMULUS_FIELDS: &[&str] = &[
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
    "somatic_map",
    "emotions",
    "physical_pleasure",
    "social_comfort",
    "playful_stimulation",
    "visceral_comfort",
    "sexual_pleasure",
    "sexual_arousal",
    "tactile_contact",
    "thermal_contact",
    "senses",
    "musculoskeletal_soreness",
    "ocular_fatigue",
    "headache",
];

/// Global somatic locations accepted without laterality prefixes.
pub const SPECIAL_SOMATIC_REGIONS: &[&str] = &["skin", "whole_body"];

/// All 76 anatomical regions and their six-zone mapping from `golem_somatic.REGION_ZONE`.
pub const SOMATIC_REGION_ZONES: &[(&str, &str)] = &[
    // Z1_Cranial_Ocular (16)
    ("scalp", "Z1_Cranial_Ocular"),
    ("head", "Z1_Cranial_Ocular"),
    ("face", "Z1_Cranial_Ocular"),
    ("forehead", "Z1_Cranial_Ocular"),
    ("temple", "Z1_Cranial_Ocular"),
    ("brow", "Z1_Cranial_Ocular"),
    ("eyelid", "Z1_Cranial_Ocular"),
    ("eye", "Z1_Cranial_Ocular"),
    ("ear", "Z1_Cranial_Ocular"),
    ("nose", "Z1_Cranial_Ocular"),
    ("cheek", "Z1_Cranial_Ocular"),
    ("jaw", "Z1_Cranial_Ocular"),
    ("mouth", "Z1_Cranial_Ocular"),
    ("lip", "Z1_Cranial_Ocular"),
    ("tongue", "Z1_Cranial_Ocular"),
    ("teeth", "Z1_Cranial_Ocular"),
    // Z2_Vocal_Cervical (4)
    ("neck", "Z2_Vocal_Cervical"),
    ("nape", "Z2_Vocal_Cervical"),
    ("throat", "Z2_Vocal_Cervical"),
    ("larynx", "Z2_Vocal_Cervical"),
    // Z3_Thoracic_Respiratory (13)
    ("chest", "Z3_Thoracic_Respiratory"),
    ("breast", "Z3_Thoracic_Respiratory"),
    ("nipple", "Z3_Thoracic_Respiratory"),
    ("areola", "Z3_Thoracic_Respiratory"),
    ("sternum", "Z3_Thoracic_Respiratory"),
    ("collarbone", "Z3_Thoracic_Respiratory"),
    ("ribs", "Z3_Thoracic_Respiratory"),
    ("lungs", "Z3_Thoracic_Respiratory"),
    ("heart", "Z3_Thoracic_Respiratory"),
    ("diaphragm", "Z3_Thoracic_Respiratory"),
    ("shoulder_blade", "Z3_Thoracic_Respiratory"),
    ("upper_back", "Z3_Thoracic_Respiratory"),
    ("back", "Z3_Thoracic_Respiratory"),
    // Z4_Abdominal_Visceral (7)
    ("abdomen", "Z4_Abdominal_Visceral"),
    ("lower_abdomen", "Z4_Abdominal_Visceral"),
    ("stomach", "Z4_Abdominal_Visceral"),
    ("gut", "Z4_Abdominal_Visceral"),
    ("solar_plexus", "Z4_Abdominal_Visceral"),
    ("flank", "Z4_Abdominal_Visceral"),
    ("lower_back", "Z4_Abdominal_Visceral"),
    // Z5_Pelvic_Kinesthetic (14)
    ("pelvis", "Z5_Pelvic_Kinesthetic"),
    ("hip", "Z5_Pelvic_Kinesthetic"),
    ("groin", "Z5_Pelvic_Kinesthetic"),
    ("genitals", "Z5_Pelvic_Kinesthetic"),
    ("pelvic_floor", "Z5_Pelvic_Kinesthetic"),
    ("perineum", "Z5_Pelvic_Kinesthetic"),
    ("clitoris", "Z5_Pelvic_Kinesthetic"),
    ("labia", "Z5_Pelvic_Kinesthetic"),
    ("vagina", "Z5_Pelvic_Kinesthetic"),
    ("penis", "Z5_Pelvic_Kinesthetic"),
    ("scrotum", "Z5_Pelvic_Kinesthetic"),
    ("bladder", "Z5_Pelvic_Kinesthetic"),
    ("buttock", "Z5_Pelvic_Kinesthetic"),
    ("tailbone", "Z5_Pelvic_Kinesthetic"),
    // Z6_Peripheral_Grounding (22)
    ("shoulder", "Z6_Peripheral_Grounding"),
    ("upper_arm", "Z6_Peripheral_Grounding"),
    ("elbow", "Z6_Peripheral_Grounding"),
    ("forearm", "Z6_Peripheral_Grounding"),
    ("wrist", "Z6_Peripheral_Grounding"),
    ("hand", "Z6_Peripheral_Grounding"),
    ("palm", "Z6_Peripheral_Grounding"),
    ("knuckle", "Z6_Peripheral_Grounding"),
    ("fingertip", "Z6_Peripheral_Grounding"),
    ("finger", "Z6_Peripheral_Grounding"),
    ("thumb", "Z6_Peripheral_Grounding"),
    ("thigh", "Z6_Peripheral_Grounding"),
    ("inner_thigh", "Z6_Peripheral_Grounding"),
    ("knee", "Z6_Peripheral_Grounding"),
    ("shin", "Z6_Peripheral_Grounding"),
    ("calf", "Z6_Peripheral_Grounding"),
    ("ankle", "Z6_Peripheral_Grounding"),
    ("foot", "Z6_Peripheral_Grounding"),
    ("arch", "Z6_Peripheral_Grounding"),
    ("heel", "Z6_Peripheral_Grounding"),
    ("sole", "Z6_Peripheral_Grounding"),
    ("toe", "Z6_Peripheral_Grounding"),
];

/// Returns `true` if `field` is a recognized Golem bodily stimulus field.
pub fn is_body_stimulus_field(field: &str) -> bool {
    BODY_STIMULUS_FIELDS.contains(&field)
}

/// Maps a somatic location (with optional `left_` or `right_` prefix) to its zone.
///
/// Returns `None` for global locations (`skin`, `whole_body`) and unknown regions.
pub fn somatic_region_zone(location: &str) -> Option<&'static str> {
    let base = location
        .strip_prefix("left_")
        .or_else(|| location.strip_prefix("right_"))
        .unwrap_or(location);
    SOMATIC_REGION_ZONES
        .iter()
        .find_map(|&(region, zone)| if region == base { Some(zone) } else { None })
}

/// Returns `true` if `location` is valid in `somatic_map` (`skin`, `whole_body`, or
/// optional `left_`/`right_` + any entry in [`SOMATIC_REGION_ZONES`]).
pub fn is_valid_somatic_region(location: &str) -> bool {
    SPECIAL_SOMATIC_REGIONS.contains(&location) || somatic_region_zone(location).is_some()
}

/// Validates a `somatic_map` JSON value against `golem_somatic.somatic_map()` rules.
///
/// Each key must be a valid somatic region mapping non-empty sensation names to
/// integer intensities in `0..=100`.
pub fn validate_somatic_map(value: &Value) -> Vec<String> {
    let mut issues = Vec::new();
    let Some(regions) = value.as_object() else {
        issues.push("somatic_map must map body regions to sensations".to_string());
        return issues;
    };

    for (location, sensations_val) in regions {
        if !is_valid_somatic_region(location) {
            issues.push(format!("Unknown somatic region: {location}"));
            continue;
        }
        let Some(sensations) = sensations_val.as_object() else {
            issues.push(format!(
                "somatic_map.{location} must map sensation names to integer intensities 0..100"
            ));
            continue;
        };
        for (name, intensity) in sensations {
            if name.trim().is_empty() {
                issues.push(format!(
                    "somatic_map.{location} contains an empty sensation name"
                ));
                continue;
            }
            let valid_int = intensity.as_i64().is_some_and(|n| (0..=100).contains(&n));
            if !valid_int {
                issues.push(format!(
                    "somatic_map.{location}.{name} must be an integer intensity from 0 to 100 (got {intensity})"
                ));
            }
        }
    }

    issues
}
