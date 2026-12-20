//! Core portable runtime types and helpers for Icarus.
//!
//! Designed to stay lightweight, zero-cloud, and FFI-friendly so virtual people
//! (character card, durable log, Golem SQLite state, and local SLM config) can
//! travel across desktop and mobile targets cleanly.

pub mod bundle;
pub mod decision;
pub mod somatic;

pub use bundle::{
    extract_card_identity, extract_yaml_scalar, is_valid_character_id, BundleValidationReport,
    CharacterBundle, GGUF_MAGIC, SQLITE3_MAGIC,
};
pub use decision::{
    check_copied_anchor_words, check_forbidden_tokens, check_reply_jargon, parse_decision,
    split_think_and_body, DecisionOutcome, ParseDecisionOptions, ParseError, SplitTurn,
    ALLOWED_DECISION_KEYS, FORBIDDEN_CONTROL_TOKENS, SYSTEM_TERMS, VALID_ACTIVITY_OPS,
    VALID_APPRAISAL_KEYS, VALID_BEHAVIOR_CHOICES, VALID_PRESSING_NEEDS, VALID_REMEMBER_KINDS,
    VALID_REQUEST_CHOICES,
};
pub use somatic::{
    is_body_stimulus_field, is_valid_somatic_region, somatic_region_zone, validate_somatic_map,
    BODY_STIMULUS_FIELDS, SOMATIC_REGION_ZONES, SPECIAL_SOMATIC_REGIONS,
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

/// FFI-friendly JSON-in / JSON-out helper for validating a portable character bundle on disk.
pub fn validate_bundle_json(
    root_dir: &str,
    character_id: &str,
    model_gguf: Option<&str>,
    lora_gguf: Option<&str>,
) -> String {
    let mut bundle =
        CharacterBundle::from_profile_dir(root_dir, character_id).discover_local_gguf();
    if let Some(model) = model_gguf {
        bundle = bundle.with_model_gguf(model);
    }
    if let Some(lora) = lora_gguf {
        bundle = bundle.with_lora_gguf(lora);
    }
    let report = bundle.validate();
    serde_json::to_string(&report).unwrap_or_else(|err| {
        format!("{{\"valid\":false,\"character_id\":\"\",\"errors\":[\"{err}\"]}}")
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use serde_json::json;

    use super::*;

    const QUIET_BODY_CHECK: &str = r#""body_check":{"ate":false,"slept":false,"sensation":"none"}"#;

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "icarus_test_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_valid_sqlite_stub(path: &std::path::Path) {
        let mut bytes = Vec::from(SQLITE3_MAGIC.as_slice());
        bytes.extend_from_slice(&[0u8; 84]);
        fs::write(path, bytes).expect("write sqlite stub");
    }

    fn write_valid_gguf_stub(path: &std::path::Path) {
        let mut bytes = Vec::from(GGUF_MAGIC.as_slice());
        bytes.extend_from_slice(&[3, 0, 0, 0, 0, 0, 0, 0]);
        fs::write(path, bytes).expect("write gguf stub");
    }

    #[test]
    fn allowed_decision_keys_has_all_19_simulacra_keys() {
        assert_eq!(ALLOWED_DECISION_KEYS.len(), 19);
        for key in [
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
        ] {
            assert!(
                ALLOWED_DECISION_KEYS.contains(&key),
                "missing expected Simulacra key: {key}"
            );
        }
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
    fn parses_valid_decision_with_think_and_character_id() {
        let raw = format!(
            "[THINK]Hold the boundary [ref 1].[/THINK]\n\
             {{\"id\":\"evt_01\",{QUIET_BODY_CHECK},\"action\":\"Nods.\",\"appraisal\":{{\"unease\":40}},\"reply\":\"Not tonight.\"}}"
        );
        let mut opts = ParseDecisionOptions::new("evt_01");
        opts.character_id = Some("talia");
        let outcome = parse_decision(&raw, &opts);
        assert!(outcome.is_valid(), "issues: {:?}", outcome.issues);
        assert_eq!(outcome.think.as_deref(), Some("Hold the boundary [ref 1]."));
        let decision = outcome.decision.expect("decision");
        assert_eq!(decision["id"], "evt_01");
        assert_eq!(decision["character_id"], "talia");
    }

    #[test]
    fn strips_null_optional_keys_but_preserves_id_and_body_check() {
        let raw = format!(
            "{{\"id\":\"evt_null\",{QUIET_BODY_CHECK},\"action\":\"Waits.\",\"plans\":null,\"learning\":null,\"dialect\":null,\"need_deferral\":null}}"
        );
        let outcome = parse_decision(&raw, &ParseDecisionOptions::new("evt_null"));
        assert!(outcome.is_valid(), "issues: {:?}", outcome.issues);
        let decision = outcome.decision.expect("decision");
        assert!(!decision.contains_key("plans"));
        assert!(!decision.contains_key("learning"));
        assert!(!decision.contains_key("dialect"));
        assert!(!decision.contains_key("need_deferral"));

        // Explicit null on body_check must NOT be stripped and must fail validation.
        let raw_null_bc = "{\"id\":\"evt_null\",\"body_check\":null,\"action\":\"Waits.\"}";
        let mut opts = ParseDecisionOptions::new("evt_null");
        opts.require_body_check = false;
        let out_null_bc = parse_decision(raw_null_bc, &opts);
        assert!(!out_null_bc.is_valid());
        assert!(out_null_bc
            .issues
            .iter()
            .any(|i| i.contains("body_check must be an object")));
    }

    #[test]
    fn validates_body_check_schema_and_cross_checks() {
        // Missing body_check fails by default.
        let missing = parse_decision(
            "{\"id\":\"evt_bc\",\"action\":\"Waits.\"}",
            &ParseDecisionOptions::new("evt_bc"),
        );
        assert!(!missing.is_valid());
        assert!(missing.issues.iter().any(|i| i.contains("body_check")));

        // Wrong keys.
        let bad_keys = parse_decision(
            "{\"id\":\"evt_bc\",\"body_check\":{\"ate\":false,\"slept\":false}}",
            &ParseDecisionOptions::new("evt_bc"),
        );
        assert!(!bad_keys.is_valid());
        assert!(bad_keys.issues.iter().any(|i| i.contains("exact keys")));

        // food_intake recorded while ate=false -> contradiction.
        let bad_food = parse_decision(
            "{\"id\":\"evt_bc\",\"body_check\":{\"ate\":false,\"slept\":false,\"sensation\":\"felt\"},\
              \"experience\":{\"stimulus\":{\"food_intake\":40}}}",
            &ParseDecisionOptions::new("evt_bc"),
        );
        assert!(!bad_food.is_valid());
        assert!(bad_food
            .issues
            .iter()
            .any(|i| i.contains("body_check.ate contradicts")));

        // food_intake recorded with ate=true and sensation=felt -> valid.
        let ok_food = parse_decision(
            "{\"id\":\"evt_bc\",\"body_check\":{\"ate\":true,\"slept\":false,\"sensation\":\"felt\"},\
              \"experience\":{\"stimulus\":{\"food_intake\":40}}}",
            &ParseDecisionOptions::new("evt_bc"),
        );
        assert!(ok_food.is_valid(), "issues: {:?}", ok_food.issues);

        // slept=true without sleeping activity -> rejected.
        let bad_sleep = parse_decision(
            "{\"id\":\"evt_bc\",\"body_check\":{\"ate\":false,\"slept\":true,\"sensation\":\"none\"}}",
            &ParseDecisionOptions::new("evt_bc"),
        );
        assert!(!bad_sleep.is_valid());
        assert!(bad_sleep
            .issues
            .iter()
            .any(|i| i.contains("body_check.slept")));

        // slept=true with sleeping activity in decision -> valid.
        let ok_sleep = parse_decision(
            "{\"id\":\"evt_bc\",\"body_check\":{\"ate\":false,\"slept\":true,\"sensation\":\"none\"},\
              \"activity\":{\"op\":\"start\",\"state\":\"sleeping\"}}",
            &ParseDecisionOptions::new("evt_bc"),
        );
        assert!(ok_sleep.is_valid(), "issues: {:?}", ok_sleep.issues);

        // slept=true when pending request is already sleeping -> valid.
        let req_sleeping = json!({"tick": {"next_history": {"activity": "sleeping"}}});
        let mut sleep_opts = ParseDecisionOptions::new("evt_bc");
        sleep_opts.request_payload = Some(&req_sleeping);
        let ok_req_sleep = parse_decision(
            "{\"id\":\"evt_bc\",\"body_check\":{\"ate\":false,\"slept\":true,\"sensation\":\"none\"}}",
            &sleep_opts,
        );
        assert!(ok_req_sleep.is_valid(), "issues: {:?}", ok_req_sleep.issues);

        // sensation="felt" without any BODY_STIMULUS_FIELDS in experience.stimulus -> rejected.
        let bad_felt = parse_decision(
            "{\"id\":\"evt_bc\",\"body_check\":{\"ate\":false,\"slept\":false,\"sensation\":\"felt\"}}",
            &ParseDecisionOptions::new("evt_bc"),
        );
        assert!(!bad_felt.is_valid());
        assert!(bad_felt
            .issues
            .iter()
            .any(|i| i.contains("body_check.sensation is \"felt\"")));
    }

    #[test]
    fn validates_somatic_regions_and_somatic_map() {
        assert_eq!(SOMATIC_REGION_ZONES.len(), 76);
        assert!(is_valid_somatic_region("skin"));
        assert!(is_valid_somatic_region("whole_body"));
        assert!(is_valid_somatic_region("left_hand"));
        assert!(is_valid_somatic_region("right_inner_thigh"));
        assert!(is_valid_somatic_region("solar_plexus"));
        assert_eq!(
            somatic_region_zone("left_temple"),
            Some("Z1_Cranial_Ocular")
        );
        assert_eq!(
            somatic_region_zone("right_ankle"),
            Some("Z6_Peripheral_Grounding")
        );
        assert_eq!(somatic_region_zone("skin"), None);

        // skin and whole_body do NOT take left_/right_ prefixes in golem_somatic.py.
        assert!(!is_valid_somatic_region("left_skin"));
        assert!(!is_valid_somatic_region("right_whole_body"));
        assert!(!is_valid_somatic_region("elbow_pit"));

        let ok_map = json!({
            "left_shoulder": {"ache": 35},
            "skin": {"goosebumps": 20},
            "whole_body": {"warmth": 100}
        });
        assert!(validate_somatic_map(&ok_map).is_empty());

        let bad_map = json!({
            "left_skin": {"tingle": 20},
            "chest": {"tightness": 105, "flutter": 40.5, "": 10}
        });
        let issues = validate_somatic_map(&bad_map);
        assert!(issues
            .iter()
            .any(|i| i.contains("Unknown somatic region: left_skin")));
        assert!(issues.iter().any(|i| i.contains("chest.tightness")));
        assert!(issues.iter().any(|i| i.contains("chest.flutter")));
        assert!(issues.iter().any(|i| i.contains("empty sensation name")));

        // Integration inside parse_decision.
        let raw_bad_somatic = "{\"id\":\"evt_som\",\"body_check\":{\"ate\":false,\"slept\":false,\"sensation\":\"felt\"},\
                               \"experience\":{\"stimulus\":{\"somatic_map\":{\"imaginary_organ\":{\"ache\":10}}}}}";
        let out = parse_decision(raw_bad_somatic, &ParseDecisionOptions::new("evt_som"));
        assert!(!out.is_valid());
        assert!(out
            .issues
            .iter()
            .any(|i| i.contains("Unknown somatic region")));
    }

    #[test]
    fn validates_need_deferral_and_misplaced_stimulus() {
        let raw_ok = format!(
            "{{\"id\":\"evt_nd\",{QUIET_BODY_CHECK},\"need_deferral\":{{\"need\":\"hunger\",\"reason\":\"Finishing the watch first.\"}}}}"
        );
        let ok = parse_decision(&raw_ok, &ParseDecisionOptions::new("evt_nd"));
        assert!(ok.is_valid(), "issues: {:?}", ok.issues);

        let raw_bad_nd = format!(
            "{{\"id\":\"evt_nd\",{QUIET_BODY_CHECK},\"need_deferral\":[{{\"need\":\"boredom\",\"reason\":\"\"}}]}}"
        );
        let bad = parse_decision(&raw_bad_nd, &ParseDecisionOptions::new("evt_nd"));
        assert!(!bad.is_valid());
        assert!(bad.issues.iter().any(|i| i.contains("need_deferral")));

        let raw_misplaced = format!(
            "{{\"id\":\"evt_mp\",{QUIET_BODY_CHECK},\"experience\":{{\"physical_pain\":30}}}}"
        );
        let mp = parse_decision(&raw_misplaced, &ParseDecisionOptions::new("evt_mp"));
        assert!(!mp.is_valid());
        assert!(mp
            .issues
            .iter()
            .any(|i| i.contains("experience.stimulus.physical_pain")));
    }

    #[test]
    fn validates_behavior_choice_and_behavior_timer_reply_ban() {
        // Valid behavior choice.
        let raw_ok = format!(
            "{{\"id\":\"evt_bh\",{QUIET_BODY_CHECK},\"behavior\":{{\"choice\":\"select\",\"branch\":\"read\",\"reason\":\"Quiet evening.\"}}}}"
        );
        let ok = parse_decision(&raw_ok, &ParseDecisionOptions::new("evt_bh"));
        assert!(ok.is_valid(), "issues: {:?}", ok.issues);

        // Invalid behavior choice value.
        let raw_bad = format!(
            "{{\"id\":\"evt_bh2\",{QUIET_BODY_CHECK},\"behavior\":{{\"choice\":\"reply\",\"branch\":\"read\"}}}}"
        );
        let bad = parse_decision(&raw_bad, &ParseDecisionOptions::new("evt_bh2"));
        assert!(!bad.is_valid());
        assert!(bad.issues.iter().any(|i| i.contains("Unknown behavior choice")));

        // behavior_timer turn with reply must be rejected.
        let request = json!({
            "event": {"id": "evt_bt", "trigger": "behavior_timer", "kind": "idle"}
        });
        let raw_timer_reply = format!(
            "{{\"id\":\"evt_bt\",{QUIET_BODY_CHECK},\"reply\":\"Hello there.\"}}"
        );
        let mut opts = ParseDecisionOptions::new("evt_bt");
        opts.request_payload = Some(&request);
        let timer_out = parse_decision(&raw_timer_reply, &opts);
        assert!(!timer_out.is_valid());
        assert!(timer_out
            .issues
            .iter()
            .any(|i| i.contains("behavior timer") || i.contains("managed by the runtime")));

        // Same decision without reply on behavior_timer is fine.
        let raw_timer_ok = format!(
            "{{\"id\":\"evt_bt\",{QUIET_BODY_CHECK},\"behavior\":{{\"choice\":\"inactive\"}}}}"
        );
        let timer_ok = parse_decision(&raw_timer_ok, &opts);
        assert!(timer_ok.is_valid(), "issues: {:?}", timer_ok.issues);
    }

    #[test]
    fn rejects_top_level_stimulus_and_root_body_fields() {
        // Top-level `stimulus` key with body fields is misplaced.
        let raw_stim = format!(
            "{{\"id\":\"evt_ts\",{QUIET_BODY_CHECK},\"stimulus\":{{\"pain\":30}}}}"
        );
        let out = parse_decision(&raw_stim, &ParseDecisionOptions::new("evt_ts"));
        assert!(!out.is_valid());
        assert!(out
            .issues
            .iter()
            .any(|i| i.contains("experience.stimulus.pain")));

        // Body stimulus field directly at decision root is misplaced.
        let raw_root = format!(
            "{{\"id\":\"evt_tr\",{QUIET_BODY_CHECK},\"exertion\":50}}"
        );
        let out_root = parse_decision(&raw_root, &ParseDecisionOptions::new("evt_tr"));
        assert!(!out_root.is_valid());
        assert!(out_root
            .issues
            .iter()
            .any(|i| i.contains("experience.stimulus.exertion")));
    }

    #[test]
    fn validates_dream_field_schema() {
        // Valid dream.
        let raw_ok = format!(
            "{{\"id\":\"evt_dr\",{QUIET_BODY_CHECK},\"dream\":{{\"scene\":\"She walks a flooded street.\",\"mood\":{{\"unease\":60}}}}}}"
        );
        let ok = parse_decision(&raw_ok, &ParseDecisionOptions::new("evt_dr"));
        assert!(ok.is_valid(), "issues: {:?}", ok.issues);

        // Missing scene.
        let raw_no_scene = format!(
            "{{\"id\":\"evt_dr2\",{QUIET_BODY_CHECK},\"dream\":{{\"mood\":{{\"joy\":80}}}}}}"
        );
        let no_scene = parse_decision(&raw_no_scene, &ParseDecisionOptions::new("evt_dr2"));
        assert!(!no_scene.is_valid());
        assert!(no_scene.issues.iter().any(|i| i.contains("dream.scene")));

        // Bad mood intensity.
        let raw_bad_mood = format!(
            "{{\"id\":\"evt_dr3\",{QUIET_BODY_CHECK},\"dream\":{{\"scene\":\"A test.\",\"mood\":{{\"joy\":200}}}}}}"
        );
        let bad_mood = parse_decision(&raw_bad_mood, &ParseDecisionOptions::new("evt_dr3"));
        assert!(!bad_mood.is_valid());
        assert!(bad_mood.issues.iter().any(|i| i.contains("dream.mood")));
    }

    #[test]
    fn senses_is_a_valid_body_stimulus_field() {
        assert!(is_body_stimulus_field("senses"));
        // senses inside experience.stimulus should not be flagged as misplaced.
        let raw = r#"{"id":"evt_sns","body_check":{"ate":false,"slept":false,"sensation":"none"},"experience":{"stimulus":{"senses":{"sight":{"intensity":50}}}}}"#;
        let out = parse_decision(raw, &ParseDecisionOptions::new("evt_sns"));
        assert!(out.is_valid(), "issues: {:?}", out.issues);
    }

    #[test]
    fn extracts_inline_think_from_fenced_json() {
        let raw = format!(
            "```json\n{{\"id\":\"evt_02\",{QUIET_BODY_CHECK},\"_think\":\"quiet beat\",\"action\":\"Waits.\"}}\n```"
        );
        let outcome = parse_decision(&raw, &ParseDecisionOptions::new("evt_02"));
        assert!(outcome.is_valid(), "issues: {:?}", outcome.issues);
        assert_eq!(outcome.think.as_deref(), Some("quiet beat"));
        let decision = outcome.decision.expect("decision");
        assert!(!decision.contains_key("_think"));
    }

    #[test]
    fn rejects_forbidden_tokens_and_jargon_and_card_copy() {
        let raw_tok =
            format!("{{\"id\":\"evt_03\",{QUIET_BODY_CHECK},\"reply\":\"Hello <think> world\"}}");
        let out_tok = parse_decision(&raw_tok, &ParseDecisionOptions::new("evt_03"));
        assert!(!out_tok.is_valid());
        assert!(out_tok.issues.iter().any(|i| i.contains("<think>")));

        let raw_jargon = format!(
            "{{\"id\":\"evt_04\",{QUIET_BODY_CHECK},\"reply\":\"My polyvagal state is in Z2.\"}}"
        );
        let out_jargon = parse_decision(&raw_jargon, &ParseDecisionOptions::new("evt_04"));
        assert!(!out_jargon.is_valid());
        assert!(out_jargon.issues.iter().any(|i| i.contains("Jargon leak")));

        let anchor = json!({
            "voice": {
                "baseline": "Speaks in clipped coastal cadences whenever harbor fog rolls past the seawall.",
                "signature_tics": "Always taps three fingers against the brass rail when thinking about tides."
            }
        });
        let raw_copy = format!(
            "{{\"id\":\"evt_05\",{QUIET_BODY_CHECK},\"reply\":\"She speaks in clipped coastal cadences whenever harbor fog rolls past the seawall.\"}}"
        );
        let mut opts = ParseDecisionOptions::new("evt_05");
        opts.identity_anchor = Some(&anchor);
        let out_copy = parse_decision(&raw_copy, &opts);
        assert!(!out_copy.is_valid());
        assert!(out_copy
            .issues
            .iter()
            .any(|i| i.contains("copies 8+ consecutive words")));

        // signature_tics is excluded from copied-card checks just like Simulacra.
        let raw_tic = format!(
            "{{\"id\":\"evt_05\",{QUIET_BODY_CHECK},\"reply\":\"Always taps three fingers against the brass rail when thinking about tides.\"}}"
        );
        let out_tic = parse_decision(&raw_tic, &opts);
        assert!(out_tic.is_valid(), "issues: {:?}", out_tic.issues);
    }

    #[test]
    fn rejects_food_intake_on_activity_start_and_bad_appraisal() {
        let raw = "{\"id\":\"evt_06\",\"body_check\":{\"ate\":true,\"slept\":false,\"sensation\":\"felt\"},\
                   \"appraisal\":{\"unease\":120,\"bogus\":5},\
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

        let raw_ok = "{\"id\":\"evt_06\",\"body_check\":{\"ate\":true,\"slept\":false,\"sensation\":\"felt\"},\
                      \"activity\":{\"op\":\"complete\",\"kind\":\"meal\"},\
                      \"experience\":{\"stimulus\":{\"food_intake\":30}},\
                      \"goal_events\":{\"finish_shift\":{\"choice\":\"pursued\",\"evidence\":\"stayed on post\"}},\
                      \"motivation_events\":{\"duty\":{\"strength\":80,\"evidence\":\"kept watch\"}}}";
        let ok = parse_decision(raw_ok, &ParseDecisionOptions::new("evt_06"));
        assert!(ok.is_valid(), "issues: {:?}", ok.issues);
    }

    #[test]
    fn validates_character_bundle_with_id_consistency_and_magic_headers() {
        let root = temp_dir("bundle");
        let char_dir = root.join("maren");
        fs::create_dir_all(&char_dir).expect("char dir");
        fs::write(
            char_dir.join("character.yaml"),
            "character_id: maren\nname: Maren\n",
        )
        .expect("card");
        fs::write(
            char_dir.join("character_log.yaml"),
            "character_id: maren\nentries: []\n",
        )
        .expect("log");
        write_valid_sqlite_stub(&char_dir.join("runtime.sqlite3"));
        write_valid_gguf_stub(&char_dir.join("lora.gguf"));

        let bundle = CharacterBundle::from_profile_dir(&root, "maren").discover_local_gguf();
        assert_eq!(bundle.lora_gguf_path, Some(char_dir.join("lora.gguf")));
        let report = bundle.validate();
        assert!(report.valid, "errors: {:?}", report.errors);
        assert_eq!(report.card_character_id.as_deref(), Some("maren"));
        assert_eq!(report.log_character_id.as_deref(), Some("maren"));
        assert!(report.missing_required.is_empty());

        // Mismatched character_id in character_log.yaml must fail.
        fs::write(
            char_dir.join("character_log.yaml"),
            "character_id: someone_else\nentries: []\n",
        )
        .expect("bad log");
        let bad_log_report = bundle.validate();
        assert!(!bad_log_report.valid);
        assert!(bad_log_report
            .errors
            .iter()
            .any(|e| e.contains("mismatch between character.yaml")));

        // Bad GGUF magic must fail.
        fs::write(
            char_dir.join("character_log.yaml"),
            "character_id: maren\nentries: []\n",
        )
        .expect("restore log");
        fs::write(char_dir.join("lora.gguf"), b"NOT_GGUF_BYTES").expect("bad gguf");
        let bad_gguf_report = bundle.validate();
        assert!(!bad_gguf_report.valid);
        assert!(bad_gguf_report
            .errors
            .iter()
            .any(|e| e.contains("GGUF magic")));

        // Bad SQLite header must fail.
        write_valid_gguf_stub(&char_dir.join("lora.gguf"));
        fs::write(char_dir.join("runtime.sqlite3"), b"not a sqlite file").expect("bad sqlite");
        let bad_db_report = bundle.validate();
        assert!(!bad_db_report.valid);
        assert!(bad_db_report
            .errors
            .iter()
            .any(|e| e.contains("SQLite format 3")));

        // Missing character fails with 3 missing_required paths.
        let missing = CharacterBundle::from_profile_dir(&root, "missing_char").validate();
        assert!(!missing.valid);
        assert_eq!(missing.missing_required.len(), 3);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ffi_json_boundaries_roundtrip_cleanly() {
        let json_str = validate_decision_json(
            &format!("{{\"id\":\"evt_ffi\",{QUIET_BODY_CHECK},\"action\":\"Listens.\"}}"),
            "evt_ffi",
            Some("maren"),
        );
        let parsed: DecisionOutcome = serde_json::from_str(&json_str).expect("valid json");
        assert!(parsed.is_valid(), "issues: {:?}", parsed.issues);
        assert_eq!(parsed.decision.unwrap()["character_id"], "maren");

        let root = temp_dir("ffi_bundle");
        let char_dir = root.join("maren");
        fs::create_dir_all(&char_dir).expect("char dir");
        fs::write(char_dir.join("character.yaml"), "name: Maren\n").expect("card");
        fs::write(char_dir.join("character_log.yaml"), "character_id: maren\n").expect("log");
        write_valid_sqlite_stub(&char_dir.join("runtime.sqlite3"));

        let bundle_json = validate_bundle_json(root.to_str().unwrap(), "maren", None, None);
        let report: BundleValidationReport =
            serde_json::from_str(&bundle_json).expect("valid report json");
        assert!(report.valid, "errors: {:?}", report.errors);

        let _ = fs::remove_dir_all(&root);
    }
}
