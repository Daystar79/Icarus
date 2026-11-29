//! Core portable runtime types and helpers for Icarus.
//!
//! Designed to stay lightweight and FFI-friendly so virtual people (character card,
//! durable log, Golem SQLite state, and local SLM config) can travel across desktop
//! and mobile targets without depending on cloud LLMs.

pub mod bundle;
pub mod decision;

pub use bundle::{BundleValidationReport, CharacterBundle};
pub use decision::{
    check_copied_anchor_words, check_forbidden_tokens, check_reply_jargon, parse_decision,
    split_think_and_body, DecisionOutcome, ParseDecisionOptions, ParseError, SplitTurn,
    ALLOWED_DECISION_KEYS, FORBIDDEN_CONTROL_TOKENS, VALID_ACTIVITY_OPS, VALID_APPRAISAL_KEYS,
};

/// FFI-friendly JSON-in / JSON-out helper for validating an SLM turn without CLI I/O.
pub fn validate_decision_json(
    raw_text: &str,
    expected_event_id: &str,
    character_id: Option<&str>,
) -> String {
    let mut opts = ParseDecisionOptions::new(expected_event_id);
    opts.character_id = character_id;
    let outcome = parse_decision(raw_text, &opts);
    serde_json::to_string(&outcome).unwrap_or_else(|err| {
        format!("{{\"decision\":null,\"think\":null,\"issues\":[\"{err}\"]}}")
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use serde_json::json;

    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("icarus_test_{label}_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn splits_leading_think_and_json_body() {
        let raw = "[THINK]keep it brief[/THINK]\n{\"id\":\"evt_1\",\"reply\":\"No.\"}";
        let split = split_think_and_body(raw).expect("valid split");
        assert_eq!(split.think, Some("keep it brief"));
        assert_eq!(split.body, "{\"id\":\"evt_1\",\"reply\":\"No.\"}");
    }

    #[test]
    fn rejects_unclosed_and_misplaced_think_blocks() {
        assert_eq!(
            split_think_and_body("[THINK]missing close {\"id\":\"evt_1\"}"),
            Err(ParseError::UnclosedThinkBlock)
        );
        assert_eq!(
            split_think_and_body("{\"id\":\"evt_1\"} [THINK]late[/THINK]"),
            Err(ParseError::MisplacedThinkTag)
        );
        assert_eq!(
            split_think_and_body("[THINK]nested [THINK]bad[/THINK] {\"id\":\"evt_1\"}"),
            Err(ParseError::MisplacedThinkTag)
        );
    }

    #[test]
    fn builds_standard_character_bundle_paths_with_optional_lora() {
        let bundle = CharacterBundle::from_profile_dir("/srv/characters", "talia")
            .with_model_gguf("/srv/models/icarus-base-q4_k_m.gguf")
            .with_lora_gguf("/srv/characters/talia/talia-lora.gguf");
        assert_eq!(bundle.character_id, "talia");
        assert_eq!(
            bundle.card_path,
            PathBuf::from("/srv/characters/talia/character.yaml")
        );
        assert_eq!(
            bundle.log_path,
            PathBuf::from("/srv/characters/talia/character_log.yaml")
        );
        assert_eq!(
            bundle.runtime_db_path,
            PathBuf::from("/srv/characters/talia/runtime.sqlite3")
        );
        assert_eq!(
            bundle.model_gguf_path,
            Some(PathBuf::from("/srv/models/icarus-base-q4_k_m.gguf"))
        );
        assert_eq!(
            bundle.lora_gguf_path,
            Some(PathBuf::from("/srv/characters/talia/talia-lora.gguf"))
        );
    }

    #[test]
    fn validates_character_bundle_on_disk() {
        let root = temp_dir("bundle");
        let char_dir = root.join("talia");
        fs::create_dir_all(&char_dir).expect("char dir");
        fs::write(char_dir.join("character.yaml"), "name: Talia\n").expect("card");
        fs::write(char_dir.join("character_log.yaml"), "entries: []\n").expect("log");
        fs::write(char_dir.join("runtime.sqlite3"), "sqlite-stub").expect("db");
        fs::write(char_dir.join("lora.gguf"), "gguf-stub").expect("lora");

        let bundle = CharacterBundle::from_profile_dir(&root, "talia").discover_local_gguf();
        assert_eq!(bundle.lora_gguf_path, Some(char_dir.join("lora.gguf")));
        let report = bundle.validate();
        assert!(report.valid, "errors: {:?}", report.errors);
        assert!(report.missing_required.is_empty());

        let missing = CharacterBundle::from_profile_dir(&root, "missing_char").validate();
        assert!(!missing.valid);
        assert_eq!(missing.missing_required.len(), 3);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn parses_valid_decision_with_think_and_character_id() {
        let raw = "[THINK]Hold the boundary [ref 1].[/THINK]\n\
                   {\"id\":\"evt_01\",\"action\":\"Nods.\",\"appraisal\":{\"unease\":40},\"reply\":\"Not tonight.\"}";
        let mut opts = ParseDecisionOptions::new("evt_01");
        opts.character_id = Some("talia");
        let outcome = parse_decision(raw, &opts);
        assert!(outcome.is_valid(), "issues: {:?}", outcome.issues);
        assert_eq!(outcome.think.as_deref(), Some("Hold the boundary [ref 1]."));
        let decision = outcome.decision.expect("decision");
        assert_eq!(decision["id"], "evt_01");
        assert_eq!(decision["character_id"], "talia");
    }

    #[test]
    fn extracts_inline_think_from_fenced_json() {
        let raw =
            "```json\n{\"id\":\"evt_02\",\"_think\":\"quiet beat\",\"action\":\"Waits.\"}\n```";
        let outcome = parse_decision(raw, &ParseDecisionOptions::new("evt_02"));
        assert!(outcome.is_valid(), "issues: {:?}", outcome.issues);
        assert_eq!(outcome.think.as_deref(), Some("quiet beat"));
        let decision = outcome.decision.expect("decision");
        assert!(!decision.contains_key("_think"));
    }

    #[test]
    fn rejects_forbidden_tokens_and_jargon_and_card_copy() {
        let raw_tok = "{\"id\":\"evt_03\",\"reply\":\"Hello <think> world\"}";
        let out_tok = parse_decision(raw_tok, &ParseDecisionOptions::new("evt_03"));
        assert!(!out_tok.is_valid());
        assert!(out_tok.issues.iter().any(|i| i.contains("<think>")));

        let raw_jargon = "{\"id\":\"evt_04\",\"reply\":\"My polyvagal state is in Z2.\"}";
        let out_jargon = parse_decision(raw_jargon, &ParseDecisionOptions::new("evt_04"));
        assert!(!out_jargon.is_valid());
        assert!(out_jargon.issues.iter().any(|i| i.contains("Jargon leak")));

        let anchor = json!({
            "voice": {
                "baseline": "Speaks in clipped coastal cadences whenever harbor fog rolls past the seawall."
            }
        });
        let raw_copy = "{\"id\":\"evt_05\",\"reply\":\"She speaks in clipped coastal cadences whenever harbor fog rolls past the seawall.\"}";
        let mut opts = ParseDecisionOptions::new("evt_05");
        opts.identity_anchor = Some(&anchor);
        let out_copy = parse_decision(raw_copy, &opts);
        assert!(!out_copy.is_valid());
        assert!(out_copy
            .issues
            .iter()
            .any(|i| i.contains("copies 8+ consecutive words")));
    }

    #[test]
    fn rejects_food_intake_on_activity_start_and_bad_appraisal() {
        let raw = "{\"id\":\"evt_06\",\"appraisal\":{\"unease\":120,\"bogus\":5},\
                   \"activity\":{\"op\":\"start\",\"kind\":\"meal\"},\
                   \"experience\":{\"stimulus\":{\"food_intake\":30}}}";
        let outcome = parse_decision(raw, &ParseDecisionOptions::new("evt_06"));
        assert!(!outcome.is_valid());
        assert!(outcome.issues.iter().any(|i| i.contains("out of range")));
        assert!(outcome
            .issues
            .iter()
            .any(|i| i.contains("Invalid appraisal key")));
        assert!(outcome.issues.iter().any(|i| i.contains("food_intake")));

        let raw_ok = "{\"id\":\"evt_06\",\"activity\":{\"op\":\"complete\",\"kind\":\"meal\"},\
                      \"experience\":{\"stimulus\":{\"food_intake\":30}},\
                      \"goal_events\":{\"finish_shift\":{\"choice\":\"pursued\",\"evidence\":\"stayed on post\"}},\
                      \"motivation_events\":{\"duty\":{\"strength\":80,\"evidence\":\"kept watch\"}}}";
        let ok = parse_decision(raw_ok, &ParseDecisionOptions::new("evt_06"));
        assert!(ok.is_valid(), "issues: {:?}", ok.issues);
    }

    #[test]
    fn ffi_json_boundary_roundtrips_cleanly() {
        let json_str = validate_decision_json(
            "{\"id\":\"evt_ffi\",\"action\":\"Listens.\"}",
            "evt_ffi",
            Some("talia"),
        );
        let parsed: DecisionOutcome = serde_json::from_str(&json_str).expect("valid json");
        assert!(parsed.is_valid());
        assert_eq!(parsed.decision.unwrap()["character_id"], "talia");
    }
}
