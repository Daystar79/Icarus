//! `[THINK]` splitting, JSON extraction, and `golem_loop.resolve()` decision validation.
//!
//! Grounded directly in `../Simulacra/scripts/golem_loop_modules/lifecycle.py` and
//! `../Simulacra/scripts/golem_somatic.py`.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::somatic::{is_body_stimulus_field, validate_somatic_map};

/// Full 19-key Simulacra `resolve()` decision contract.
pub const ALLOWED_DECISION_KEYS: &[&str] = &[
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
];

pub const VALID_APPRAISAL_KEYS: &[&str] =
    &["interest", "attraction", "disgust", "unease", "uncertainty"];

pub const VALID_ACTIVITY_OPS: &[&str] = &["start", "complete", "extend", "interrupt", "resume"];

pub const VALID_PRESSING_NEEDS: &[&str] = &["sleep_debt", "hunger", "fatigue"];

pub const VALID_REMEMBER_KINDS: &[&str] = &["detailed", "footnote", "dream"];

/// Valid `behavior.choice` values from `behavior.CHOICES` in the updated Simulacra.
pub const VALID_BEHAVIOR_CHOICES: &[&str] = &[
    "select",
    "continue",
    "interrupt",
    "refuse",
    "defer",
    "withdraw",
    "propose",
    "inactive",
];

/// Valid `behavior.request_choice` values from `behavior.REQUEST_CHOICES`.
pub const VALID_REQUEST_CHOICES: &[&str] = &["accept", "refuse", "defer", "withdraw"];

pub const FORBIDDEN_CONTROL_TOKENS: &[&str] = &[
    "[INST]",
    "[/INST]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "<s>",
    "</s>",
    "<think>",
    "</think>",
];

/// Framework terminology that must never appear on the page (`lifecycle.SYSTEM_TERMS`).
pub const SYSTEM_TERMS: &[&str] = &[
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
];

/// Case-insensitive word-boundary jargon phrases that must never leak into `reply`.
const BANNED_PROSE_JARGON: &[(&str, bool)] = &[
    ("polyvagal", true),
    ("z1", true),
    ("z2", true),
    ("z3", true),
    ("z4", true),
    ("z5", true),
    ("z6", true),
    ("somatic zone", false),
    ("reactive regime", true),
    ("deliberative regime", true),
    ("cognitive_regime", true),
    ("constrained_deliberative", true),
    ("constrained deliberative", true),
    ("pressure_band", true),
    ("pressure band", true),
    ("cognitive bias", true),
    ("arbitration_status", true),
    ("bypassed_reactive", true),
    ("mask_strain", true),
    ("mask strain", true),
    ("mask_fracture", true),
    ("inner split", true),
    ("subconscious_visceral_truth", true),
    ("conscious_rationalization", true),
    ("polyvagal_mode", true),
    ("defensive_active", true),
    ("generative_active", true),
    ("ventral_grounded", true),
    ("sympathetic_mobilized", true),
    ("dorsal_freeze", true),
    ("dissociated_tunnel", true),
    ("arbitrated", true),
    ("autonomic_surge", true),
    ("internal_friction", true),
    ("salience", true),
    ("somatic_map", true),
    ("priority_arbitration", true),
    ("sensory_tunneling", true),
    ("defense_posture", true),
    ("relational_momentum", true),
    ("psychosomatic", true),
    ("adrenaline", true),
    ("dopamine", true),
    ("serotonin", true),
    ("oxytocin", true),
    ("vasopressin", true),
    ("endorphins", true),
    ("melatonin", true),
    ("cortisol", true),
    ("endocrine", true),
    ("autonomic", true),
    ("ocular fatigue", true),
    ("ocular strain", true),
    ("sleep debt", true),
    ("social comfort", true),
    ("visceral comfort", true),
    ("playful stimulation", true),
    ("peripheral perfusion", true),
    ("postural bracing", true),
    ("register shift", true),
    ("energy expenditure", true),
];

/// Descriptive card fields checked for 8+ consecutive copied words (`lifecycle.copied_card_field`).
const COPIED_CARD_FIELDS: &[&str] = &[
    "physical",
    "voice",
    "voice_archetype",
    "default_somatic_alignment",
    "cognitive_bias",
    "cognitive_gift",
    "goals",
    "motivations",
    "incentives",
    "history_anchors",
    "relationships",
    "depth_of_knowledge",
    "pleasure_sources",
    "physical_pleasure_sources",
    "sexual_pleasure_sources",
];

/// Result of splitting an optional leading `[THINK]...[/THINK]` block from an SLM turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitTurn<'a> {
    pub think: Option<&'a str>,
    pub body: &'a str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    UnclosedThinkBlock,
    MisplacedThinkTag,
    EmptyBody,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParseError::UnclosedThinkBlock => write!(f, "Unclosed [THINK] block"),
            ParseError::MisplacedThinkTag => {
                write!(
                    f,
                    "[THINK] tag must appear only once at the start of the turn"
                )
            }
            ParseError::EmptyBody => write!(f, "Output body after [THINK] is empty"),
        }
    }
}

impl std::error::Error for ParseError {}

/// Options controlling [`parse_decision`] validation.
#[derive(Debug, Clone)]
pub struct ParseDecisionOptions<'a> {
    pub expected_event_id: &'a str,
    pub character_id: Option<&'a str>,
    pub identity_anchor: Option<&'a Value>,
    pub check_jargon: bool,
    /// Live pending Golem request, used for consistency and sleeping-state cross-checks.
    pub request_payload: Option<&'a Value>,
    /// Recent rendered replies used to detect repeated phrasing and openers.
    pub recent_replies: Option<&'a [String]>,
    /// Require non-empty dialogue for incoming events.
    pub require_reply: bool,
    /// Require signed `body_check` on every decision (defaults to `true`, matching Golem).
    pub require_body_check: bool,
}

impl<'a> ParseDecisionOptions<'a> {
    pub fn new(expected_event_id: &'a str) -> Self {
        Self {
            expected_event_id,
            character_id: None,
            identity_anchor: None,
            check_jargon: true,
            request_payload: None,
            recent_replies: None,
            require_reply: false,
            require_body_check: true,
        }
    }
}

/// FFI-friendly outcome of parsing and validating an SLM decision turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionOutcome {
    pub decision: Option<Map<String, Value>>,
    pub think: Option<String>,
    pub issues: Vec<String>,
}

impl DecisionOutcome {
    pub fn is_valid(&self) -> bool {
        self.decision.is_some() && self.issues.is_empty()
    }
}

/// Extracts an optional leading `[THINK]...[/THINK]` block from raw SLM output.
pub fn split_think_and_body(raw: &str) -> Result<SplitTurn<'_>, ParseError> {
    let trimmed = raw.trim();
    if let Some(after_open) = trimmed.strip_prefix("[THINK]") {
        let Some(end_idx) = after_open.find("[/THINK]") else {
            return Err(ParseError::UnclosedThinkBlock);
        };
        let think = after_open[..end_idx].trim();
        let body = after_open[end_idx + "[/THINK]".len()..].trim();
        if think.contains("[THINK]") || body.contains("[THINK]") || body.contains("[/THINK]") {
            return Err(ParseError::MisplacedThinkTag);
        }
        if body.is_empty() {
            return Err(ParseError::EmptyBody);
        }
        return Ok(SplitTurn {
            think: Some(think),
            body,
        });
    }

    if trimmed.contains("[THINK]") || trimmed.contains("[/THINK]") {
        return Err(ParseError::MisplacedThinkTag);
    }
    if trimmed.is_empty() {
        return Err(ParseError::EmptyBody);
    }
    Ok(SplitTurn {
        think: None,
        body: trimmed,
    })
}

/// Checks for forbidden Mistral/XML control tokens in assistant output.
pub fn check_forbidden_tokens(text: &str) -> Vec<String> {
    let mut issues = Vec::new();
    for tok in FORBIDDEN_CONTROL_TOKENS {
        if text.contains(tok) {
            issues.push(format!("Forbidden control token {tok} in output"));
        }
    }
    issues
}

/// Checks `reply` text for leaked Simulacra/Golem internal jargon.
pub fn check_reply_jargon(reply: &str) -> Vec<String> {
    let lower = reply.to_ascii_lowercase();
    let mut issues = Vec::new();
    for &(phrase, require_end_boundary) in BANNED_PROSE_JARGON {
        if contains_word_phrase(&lower, phrase, require_end_boundary) {
            issues.push(format!("Jargon leak in reply: '{phrase}'"));
        }
    }
    issues
}

/// Mirrors `golem_loop.copied_card_field`: flags 8+ consecutive words copied from
/// descriptive card / `identity_anchor` fields (excluding `signature_tics`).
pub fn check_copied_anchor_words(identity_anchor: &Value, reply: &str) -> Option<String> {
    let reply_words = tokenize_words(reply);
    if reply_words.len() < 8 {
        return None;
    }
    let reply_ngrams: HashSet<String> = reply_words.windows(8).map(|w| w.join(" ")).collect();

    let Some(obj) = identity_anchor.as_object() else {
        return None;
    };

    let mut candidates: Vec<(String, &str)> = Vec::new();
    for &field in COPIED_CARD_FIELDS {
        if let Some(val) = obj.get(field) {
            collect_descriptions(val, field, &mut candidates);
        }
    }

    for (field_name, text) in candidates {
        let words = tokenize_words(text);
        if words.len() < 8 {
            continue;
        }
        for window in words.windows(8) {
            if reply_ngrams.contains(&window.join(" ")) {
                return Some(field_name);
            }
        }
    }
    None
}

fn collect_descriptions<'a>(value: &'a Value, path: &str, out: &mut Vec<(String, &'a str)>) {
    match value {
        Value::String(s) => out.push((path.to_string(), s.as_str())),
        Value::Object(map) => {
            for (key, child) in map {
                if key != "signature_tics" {
                    collect_descriptions(child, &format!("{path}.{key}"), out);
                }
            }
        }
        Value::Array(arr) => {
            for (idx, child) in arr.iter().enumerate() {
                collect_descriptions(child, &format!("{path}[{idx}]"), out);
            }
        }
        _ => {}
    }
}

/// Parses and validates raw SLM output against the full 19-key `golem_loop.resolve()` contract.
pub fn parse_decision(raw_text: &str, opts: &ParseDecisionOptions<'_>) -> DecisionOutcome {
    let mut issues = Vec::new();
    let (mut think, body) = match split_think_and_body(raw_text) {
        Ok(split) => (split.think.map(str::to_string), split.body),
        Err(err) => {
            issues.push(err.to_string());
            (None, raw_text.trim())
        }
    };

    issues.extend(check_forbidden_tokens(raw_text));

    let Some(mut obj) = extract_json_object(body) else {
        issues.push("Output does not contain a valid JSON object".to_string());
        return DecisionOutcome {
            decision: None,
            think,
            issues,
        };
    };

    // Allow teacher models that place private reasoning in `_think`.
    if let Some(inline_think) = obj.remove("_think") {
        if let Some(s) = inline_think.as_str() {
            if think.is_none() {
                think = Some(s.to_string());
            }
        }
    }

    // Strip explicit JSON null values on optional keys (preserving `id` and `body_check`).
    obj.retain(|key, val| key == "id" || key == "body_check" || !val.is_null());

    // 1. Event ID check.
    match obj.get("id").and_then(Value::as_str) {
        Some(id) if id == opts.expected_event_id => {}
        other => {
            issues.push(format!(
                "Decision id {other:?} does not match expected {:?}",
                opts.expected_event_id
            ));
        }
    }

    // 2. Allowed keys check (full 19-key Golem contract).
    let mut unknown: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !ALLOWED_DECISION_KEYS.contains(k))
        .collect();
    unknown.sort_unstable();
    if !unknown.is_empty() {
        issues.push(format!("Unexpected decision keys: {}", unknown.join(", ")));
    }

    // 2b. behavior_timer turns must never emit a reply (managed by the runtime).
    if request_is_behavior_timer(opts.request_payload) && obj.contains_key("reply") {
        issues.push(
            "The behavior timer is managed by the runtime; use behavior contact to send an autonomous message"
                .to_string(),
        );
    }

    // 2c. Top-level `stimulus` key is misplaced — bodily stimulus fields belong under
    // experience.stimulus, not at the decision root.
    if let Some(top_stim) = obj.get("stimulus") {
        if let Some(stim_obj) = top_stim.as_object() {
            let mut misplaced: Vec<&str> = stim_obj
                .keys()
                .map(String::as_str)
                .filter(|&k| is_body_stimulus_field(k) || k == "activity")
                .collect();
            misplaced.sort_unstable();
            if !misplaced.is_empty() {
                let paths: Vec<String> = misplaced
                    .iter()
                    .map(|k| format!("experience.stimulus.{k}"))
                    .collect();
                issues.push(format!(
                    "Move misplaced stimulus fields to {}",
                    paths.join(", ")
                ));
            }
        }
    }
    // Top-level body stimulus fields directly on the decision root are also misplaced.
    {
        let mut misplaced: Vec<&str> = obj
            .keys()
            .map(String::as_str)
            .filter(|&k| is_body_stimulus_field(k))
            .collect();
        misplaced.sort_unstable();
        if !misplaced.is_empty() {
            let paths: Vec<String> = misplaced
                .iter()
                .map(|k| format!("experience.stimulus.{k}"))
                .collect();
            issues.push(format!(
                "Move misplaced stimulus fields to {}",
                paths.join(", ")
            ));
        }
    }

    // 3. String fields: action, outcome, reply, dialect.
    for text_key in ["action", "outcome", "reply"] {
        if let Some(val) = obj.get(text_key) {
            if !val.is_string() {
                issues.push(format!("{text_key} must be a string"));
            }
        }
    }
    if let Some(dialect_val) = obj.get("dialect") {
        if !dialect_val.as_str().is_some_and(|s| !s.trim().is_empty()) {
            issues.push("dialect must be a non-empty string".to_string());
        }
    }

    // 4. Appraisal validation.
    if let Some(appraisal_val) = obj.get("appraisal") {
        validate_appraisal(appraisal_val, &mut issues);
    }

    // 5. Activity validation.
    let mut activity_op: Option<String> = None;
    let mut activity_state: Option<String> = None;
    let mut activity_has_food = false;
    if let Some(activity_val) = obj.get("activity") {
        match activity_val.as_object() {
            None => issues.push("activity must be an object".to_string()),
            Some(activity) => {
                match activity.get("op").and_then(Value::as_str) {
                    Some(valid_op) if VALID_ACTIVITY_OPS.contains(&valid_op) => {
                        activity_op = Some(valid_op.to_string());
                    }
                    other => issues.push(format!("Invalid activity.op: {other:?}")),
                }
                if let Some(st) = activity.get("state").and_then(Value::as_str) {
                    activity_state = Some(st.to_string());
                }
                if let Some(effects) = activity.get("effects").and_then(Value::as_object) {
                    activity_has_food = effects.contains_key("food_intake");
                }
            }
        }
    }

    // 6. Experience & stimulus validation (including somatic_map and misplaced fields).
    let mut exp_has_food = false;
    let mut stim_has_food = false;
    let mut stim_has_body_field = false;
    if let Some(exp_val) = obj.get("experience") {
        match exp_val.as_object() {
            None => issues.push("experience must be an object".to_string()),
            Some(experience) => {
                // Misplaced bodily stimulus fields directly under `experience` (except `food_intake`).
                let mut misplaced: Vec<&str> = experience
                    .keys()
                    .map(String::as_str)
                    .filter(|&k| {
                        (is_body_stimulus_field(k) && k != "food_intake") || k == "activity"
                    })
                    .collect();
                misplaced.sort_unstable();
                if !misplaced.is_empty() {
                    let paths: Vec<String> = misplaced
                        .iter()
                        .map(|k| format!("experience.stimulus.{k}"))
                        .collect();
                    issues.push(format!(
                        "Move misplaced stimulus fields to {}",
                        paths.join(", ")
                    ));
                }

                exp_has_food = experience.contains_key("food_intake");
                if let Some(fi) = experience.get("food_intake") {
                    validate_food_intake("experience.food_intake", fi, &mut issues);
                }

                let stimulus_obj = match experience.get("stimulus") {
                    None => None,
                    Some(stim) => match stim.as_object() {
                        Some(m) => Some(m),
                        None => {
                            issues.push("experience.stimulus must be an object".to_string());
                            None
                        }
                    },
                };

                if let Some(stim) = stimulus_obj {
                    if stim.contains_key("event_at") || stim.contains_key("elapsed_ms") {
                        issues.push(
                            "experience.stimulus cannot override event timing (event_at/elapsed_ms)"
                                .to_string(),
                        );
                    }
                    stim_has_food = stim.contains_key("food_intake");
                    if let Some(fi) = stim.get("food_intake") {
                        validate_food_intake("experience.stimulus.food_intake", fi, &mut issues);
                    }
                    stim_has_body_field = stim.keys().any(|k| is_body_stimulus_field(k));
                    if let Some(somatic_val) = stim.get("somatic_map") {
                        issues.extend(validate_somatic_map(somatic_val));
                    }
                }

                if activity_op.as_deref() == Some("start") && (exp_has_food || stim_has_food) {
                    issues.push(
                        "food_intake must not be set when activity.op is 'start'".to_string(),
                    );
                }
                if obj.contains_key("appraisal") && experience.contains_key("appraisal") {
                    issues.push(
                        "Supply appraisal once, not in both top-level and experience".to_string(),
                    );
                }
                if let Some(exp_appraisal) = experience.get("appraisal") {
                    validate_appraisal(exp_appraisal, &mut issues);
                }
            }
        }
    }

    // 7. Signed `body_check` validation & structured cross-checks.
    match obj.get("body_check") {
        None => {
            if opts.require_body_check {
                issues.push(
                    "Decision requires a signed body_check: {\"ate\": bool, \"slept\": bool, \"sensation\": \"none\"|\"felt\"}"
                        .to_string(),
                );
            }
        }
        Some(bc_val) => {
            validate_body_check(
                bc_val,
                activity_has_food || exp_has_food || stim_has_food,
                activity_state.as_deref() == Some("sleeping")
                    || request_is_sleeping(opts.request_payload),
                stim_has_body_field,
                &mut issues,
            );
        }
    }

    // 8. `need_deferral` validation.
    if let Some(deferral_val) = obj.get("need_deferral") {
        validate_need_deferral(deferral_val, &mut issues);
    }

    // 9. `goal_events`, `motivation_events`, `plans`, `learning`, `remember`.
    if let Some(goal_events_val) = obj.get("goal_events") {
        validate_goal_events(goal_events_val, &mut issues);
    }
    if let Some(motivation_events_val) = obj.get("motivation_events") {
        validate_motivation_events(motivation_events_val, &mut issues);
    }
    if let Some(plans_val) = obj.get("plans") {
        validate_plans(plans_val, &mut issues);
    }
    if let Some(learning_val) = obj.get("learning") {
        validate_learning(learning_val, &mut issues);
    }
    if let Some(remember_val) = obj.get("remember") {
        validate_remember(remember_val, &mut issues);
    }

    // 9b. `behavior` choice validation (matches behavior.validate_choice).
    if let Some(behavior_val) = obj.get("behavior") {
        validate_behavior(behavior_val, &mut issues);
    }

    // 9c. `dream` validation (matches dreams.waking_trace).
    if let Some(dream_val) = obj.get("dream") {
        validate_dream(dream_val, &mut issues);
    }

    // 10. Reply hygiene, card-copy anti-leak, repetition, and character consistency.
    if let Some(reply) = obj.get("reply").and_then(Value::as_str) {
        if opts.check_jargon {
            issues.extend(check_reply_jargon(reply));
        }
        if let Some(anchor) = opts.identity_anchor {
            if let Some(field) = check_copied_anchor_words(anchor, reply) {
                issues.push(format!(
                    "reply copies 8+ consecutive words from identity_anchor field {field}"
                ));
            }
        }
        if let Some(recent) = opts.recent_replies {
            if repeated_reply_phrase(recent, reply).is_some() {
                issues.push(
                    "reply repeats a phrase from recent turns; vary your phrasing".to_string(),
                );
            }
            if repeated_reply_opener(recent, reply).is_some() {
                issues.push(
                    "reply repeats a stage-direction opener from recent turns; vary your opening"
                        .to_string(),
                );
            }
        }
        if let Some(request) = opts.request_payload {
            if let Some(reason) = consistency_violation(request, reply) {
                if reason != "off_page_matrix" || !opts.check_jargon {
                    issues.push(format!("reply violates character consistency ({reason})"));
                }
            }
        }
    }
    if opts.require_reply
        && !obj
            .get("reply")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
    {
        issues.push("incoming event requires a non-empty reply string".to_string());
    }

    // 11. Fill character_id when supplied by the host and absent from the turn.
    if let Some(cid) = opts.character_id {
        if !obj.contains_key("character_id") {
            obj.insert("character_id".to_string(), Value::String(cid.to_string()));
        }
    }

    DecisionOutcome {
        decision: if issues.is_empty() { Some(obj) } else { None },
        think,
        issues,
    }
}

fn validate_appraisal(appraisal_val: &Value, issues: &mut Vec<String>) {
    match appraisal_val.as_object() {
        None => issues.push("appraisal must be an object".to_string()),
        Some(appraisal) => {
            for (key, val) in appraisal {
                if !VALID_APPRAISAL_KEYS.contains(&key.as_str()) {
                    issues.push(format!("Invalid appraisal key: {key}"));
                } else if let Some(num) = val.as_f64() {
                    if !(0.0..=100.0).contains(&num) {
                        issues.push(format!("Appraisal {key} out of range 0..100: {val}"));
                    }
                } else {
                    issues.push(format!("Appraisal {key} out of range 0..100: {val}"));
                }
            }
        }
    }
}

fn validate_food_intake(path: &str, value: &Value, issues: &mut Vec<String>) {
    let valid = value.as_i64().is_some_and(|n| (0..=100).contains(&n));
    if !valid {
        issues.push(format!(
            "{path} must be an integer score from 0 to 100 (got {value})"
        ));
    }
}

fn validate_body_check(
    bc_val: &Value,
    meal_recorded: bool,
    sleeping_now: bool,
    stim_has_body_field: bool,
    issues: &mut Vec<String>,
) {
    let Some(bc) = bc_val.as_object() else {
        issues.push("body_check must be an object".to_string());
        return;
    };

    let exact_keys = bc.len() == 3
        && bc.contains_key("ate")
        && bc.contains_key("slept")
        && bc.contains_key("sensation");
    if !exact_keys {
        issues.push("body_check requires exact keys: ate, slept, sensation".to_string());
        return;
    }

    let ate = bc["ate"].as_bool();
    let slept = bc["slept"].as_bool();
    if ate.is_none() || slept.is_none() {
        issues.push("body_check ate and slept must be booleans".to_string());
    }

    let sensation = bc["sensation"].as_str();
    if !matches!(sensation, Some("none" | "felt")) {
        issues.push("body_check sensation must be \"none\" or \"felt\"".to_string());
        return;
    }

    let (Some(ate), Some(slept), Some(sensation)) = (ate, slept, sensation) else {
        return;
    };

    if meal_recorded && !ate {
        issues.push(
            "Food intake is recorded this turn; body_check.ate contradicts the record".to_string(),
        );
    }
    if slept && !sleeping_now {
        issues
            .push("body_check.slept is asserted without a sleeping activity this turn".to_string());
    }
    if sensation == "felt" && !stim_has_body_field {
        issues.push(
            "body_check.sensation is \"felt\" without a bodily field in experience.stimulus"
                .to_string(),
        );
    }
}

fn request_is_sleeping(request_payload: Option<&Value>) -> bool {
    let Some(req) = request_payload else {
        return false;
    };
    let source = req.get("dynamic_turn").unwrap_or(req);
    source
        .pointer("/tick/next_history/activity")
        .and_then(Value::as_str)
        == Some("sleeping")
        || source.pointer("/body/activity").and_then(Value::as_str) == Some("sleeping")
}

/// Returns true when the pending request's event trigger is `behavior_timer`.
fn request_is_behavior_timer(request_payload: Option<&Value>) -> bool {
    let Some(req) = request_payload else {
        return false;
    };
    let source = req.get("dynamic_turn").unwrap_or(req);
    source
        .pointer("/event/trigger")
        .and_then(Value::as_str)
        == Some("behavior_timer")
}

/// Validates a `behavior` decision object against `behavior.validate_choice` rules.
fn validate_behavior(behavior_val: &Value, issues: &mut Vec<String>) {
    let Some(choice) = behavior_val.as_object() else {
        issues.push("behavior must be an object".to_string());
        return;
    };
    let valid_keys = [
        "choice",
        "branch",
        "reason",
        "discovery",
        "recipient",
        "message",
        "delivery_id",
        "request_choice",
    ];
    if choice.keys().any(|k| !valid_keys.contains(&k.as_str())) {
        issues.push("Invalid behavior decision fields".to_string());
    }
    let choice_val = choice.get("choice").and_then(Value::as_str);
    if !choice_val.is_some_and(|c| VALID_BEHAVIOR_CHOICES.contains(&c)) {
        issues.push(format!(
            "Unknown behavior choice: {choice_val:?} (must be one of {})",
            VALID_BEHAVIOR_CHOICES.join(", ")
        ));
    }
    if let Some(rc) = choice.get("request_choice") {
        if !rc
            .as_str()
            .is_some_and(|s| VALID_REQUEST_CHOICES.contains(&s))
        {
            issues.push(
                "behavior.request_choice must be accept, refuse, defer, or withdraw".to_string(),
            );
        }
    }
    // An outbound contact (select + branch=contact) requires message and recipient,
    // and must not coexist with a top-level reply.
    if choice_val == Some("select") && choice.get("branch").and_then(Value::as_str) == Some("contact") {
        if !choice
            .get("message")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
        {
            issues.push("An outbound contact requires a non-empty message".to_string());
        }
        if !choice
            .get("recipient")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
        {
            issues.push("An outbound contact requires a recipient".to_string());
        }
    }
    if let Some(did) = choice.get("delivery_id") {
        if choice_val != Some("withdraw") {
            issues.push("Only withdrawal may include a delivery_id".to_string());
        }
        if !did.as_str().is_some_and(|s| !s.trim().is_empty()) {
            issues.push("behavior.delivery_id must be non-empty text".to_string());
        }
    }
}

/// Validates a `dream` decision object against `dreams.waking_trace` rules.
fn validate_dream(dream_val: &Value, issues: &mut Vec<String>) {
    let Some(dream) = dream_val.as_object() else {
        issues.push("dream must be an object with scene and optional fragment/cues/mood".to_string());
        return;
    };
    let valid_keys = ["scene", "fragment", "cues", "mood"];
    if dream.keys().any(|k| !valid_keys.contains(&k.as_str())) {
        issues.push("dream must contain only scene, fragment, cues, or mood".to_string());
    }
    let scene_ok = dream
        .get("scene")
        .and_then(Value::as_str)
        .is_some_and(|s| {
            let len = s.trim().len();
            (1..=2000).contains(&len)
        });
    if !scene_ok {
        issues.push("dream.scene requires 1-2000 characters".to_string());
    }
    if dream.contains_key("fragment") || dream.contains_key("cues") {
        let frag_ok = dream
            .get("fragment")
            .and_then(Value::as_str)
            .is_some_and(|s| {
                let len = s.trim().len();
                (1..=320).contains(&len)
            });
        if !frag_ok {
            issues.push("dream.fragment requires 1-320 characters".to_string());
        }
        let cues_ok = dream.get("cues").and_then(Value::as_array).is_some_and(|arr| {
            (1..=8).contains(&arr.len())
                && arr
                    .iter()
                    .all(|c| c.as_str().is_some_and(|s| (1..=60).contains(&s.trim().len())))
        });
        if !cues_ok {
            issues.push("dream.cues requires 1-8 short recall words or phrases (1-60 chars each)".to_string());
        }
    }
    if let Some(mood) = dream.get("mood") {
        let mood_ok = mood.as_object().is_some_and(|m| {
            m.len() == 1
                && m.iter().all(|(name, strength)| {
                    name.trim().len() >= 1
                        && name.trim().len() <= 60
                        && strength.as_i64().is_some_and(|n| (1..=100).contains(&n))
                })
        });
        if !mood_ok {
            issues.push(
                "dream.mood requires one emotion name (1-60 chars) and integer intensity 1-100"
                    .to_string(),
            );
        }
    }
}

fn validate_need_deferral(val: &Value, issues: &mut Vec<String>) {
    let items: Vec<&Value> = if val.is_object() {
        vec![val]
    } else if let Some(arr) = val.as_array() {
        if arr.iter().any(|v| !v.is_object()) {
            issues.push("need_deferral must be an object or array of objects".to_string());
            return;
        }
        arr.iter().collect()
    } else {
        issues.push("need_deferral must be an object or array of objects".to_string());
        return;
    };

    for item in items {
        let valid_need = item
            .get("need")
            .and_then(Value::as_str)
            .is_some_and(|s| VALID_PRESSING_NEEDS.contains(&s.trim()));
        let valid_reason = item
            .get("reason")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
        if !valid_need || !valid_reason {
            issues.push(
                "A need_deferral entry requires a pressing need (sleep_debt, hunger, fatigue) and a non-empty reason"
                    .to_string(),
            );
        }
    }
}

fn validate_goal_events(goal_events_val: &Value, issues: &mut Vec<String>) {
    let valid_fields = [
        "objective",
        "motivation",
        "horizon",
        "progress",
        "status",
        "commitment",
    ];
    let valid_keys = [
        "objective",
        "motivation",
        "horizon",
        "progress",
        "status",
        "commitment",
        "evidence",
        "choice",
    ];
    let statuses = ["active", "blocked", "dormant", "completed", "abandoned"];
    let choices = ["pursued", "passed", "prevented"];

    let Some(events) = goal_events_val.as_object() else {
        issues.push("goal_events must be an object keyed by goal ID".to_string());
        return;
    };

    for (id, change_val) in events {
        let Some(change) = change_val.as_object() else {
            issues.push(
                "each goal_events entry must map a non-empty goal ID to an object".to_string(),
            );
            continue;
        };
        if id.trim().is_empty() {
            issues.push(
                "each goal_events entry must map a non-empty goal ID to an object".to_string(),
            );
        }
        if change.keys().any(|k| !valid_keys.contains(&k.as_str())) {
            issues.push(format!("goal_events.{id} has unknown keys"));
        }
        if !change
            .get("evidence")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
        {
            issues.push(format!(
                "goal_events.{id} requires a non-empty 'evidence' string"
            ));
        }
        if !change.contains_key("choice") && !valid_fields.iter().any(|k| change.contains_key(*k)) {
            issues.push(format!(
                "goal_events.{id} requires 'choice' or a goal amendment"
            ));
        }
        if change
            .get("status")
            .is_some_and(|v| !v.as_str().is_some_and(|s| statuses.contains(&s)))
        {
            issues.push(format!("goal_events.{id}.status is invalid"));
        }
        if change
            .get("choice")
            .is_some_and(|v| !v.as_str().is_some_and(|s| choices.contains(&s)))
        {
            issues.push(format!(
                "goal_events.{id}.choice must be pursued, passed, or prevented"
            ));
        }
        if change
            .values()
            .any(|v| !v.as_str().is_some_and(|s| !s.trim().is_empty()))
        {
            issues.push(format!(
                "goal_events.{id} values must all be non-empty strings"
            ));
        }
    }
}

fn validate_motivation_events(motivation_events_val: &Value, issues: &mut Vec<String>) {
    let change_fields = ["reason", "strength", "status"];
    let valid_keys = ["reason", "strength", "status", "evidence"];
    let statuses = ["active", "dormant", "abandoned"];

    let Some(events) = motivation_events_val.as_object() else {
        issues.push("motivation_events must be an object keyed by motivation ID".to_string());
        return;
    };

    for (id, change_val) in events {
        let Some(change) = change_val.as_object() else {
            issues.push(
                "each motivation_events entry must map a non-empty ID to an object".to_string(),
            );
            continue;
        };
        if id.trim().is_empty() {
            issues.push(
                "each motivation_events entry must map a non-empty ID to an object".to_string(),
            );
        }
        if change.keys().any(|k| !valid_keys.contains(&k.as_str())) {
            issues.push(format!("motivation_events.{id} has unknown keys"));
        }
        if !change
            .get("evidence")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
        {
            issues.push(format!(
                "motivation_events.{id} requires a non-empty 'evidence' string"
            ));
        }
        if !change_fields.iter().any(|k| change.contains_key(*k)) {
            issues.push(format!(
                "motivation_events.{id} requires at least one change field (reason, strength, or status)"
            ));
        }
        if change
            .get("reason")
            .is_some_and(|v| !v.as_str().is_some_and(|s| !s.trim().is_empty()))
        {
            issues.push(format!(
                "motivation_events.{id}.reason must be a non-empty string"
            ));
        }
        if change
            .get("strength")
            .is_some_and(|v| v.as_i64().is_none_or(|n| !(0..=100).contains(&n)))
        {
            issues.push(format!(
                "motivation_events.{id}.strength must be an integer 0..100"
            ));
        }
        if change
            .get("status")
            .is_some_and(|v| !v.as_str().is_some_and(|s| statuses.contains(&s)))
        {
            issues.push(format!("motivation_events.{id}.status is invalid"));
        }
    }
}

fn validate_plans(plans_val: &Value, issues: &mut Vec<String>) {
    let Some(arr) = plans_val.as_array() else {
        issues.push("plans must be an array of objects".to_string());
        return;
    };
    for (idx, plan_val) in arr.iter().enumerate() {
        let Some(plan) = plan_val.as_object() else {
            issues.push("plans must be an array of objects".to_string());
            continue;
        };
        if let Some(pid) = plan.get("id") {
            let ok = pid
                .as_str()
                .is_some_and(|s| !s.trim().is_empty() && !s.starts_with("idle:"));
            if !ok {
                issues.push(format!(
                    "plans[{idx}].id must be a non-empty string not starting with 'idle:'"
                ));
            }
        }
        if let Some(ctx) = plan.get("context") {
            if !ctx.is_string() {
                issues.push(format!("plans[{idx}].context must be a string"));
            }
        }
    }
}

fn validate_learning(learning_val: &Value, issues: &mut Vec<String>) {
    let Some(learning) = learning_val.as_object() else {
        issues.push("learning must be an object".to_string());
        return;
    };
    if !learning
        .get("topic")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
    {
        issues.push("learning.topic must be a non-empty string".to_string());
    }
    if !learning
        .get("observation")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty())
    {
        issues.push("learning.observation must be a non-empty string".to_string());
    }
    if let Some(sources) = learning.get("sources") {
        match sources.as_array() {
            Some(arr) if arr.iter().all(Value::is_string) => {}
            _ => issues.push("learning.sources must be an array of strings".to_string()),
        }
    }
}

fn validate_remember(remember: &Value, issues: &mut Vec<String>) {
    let items: Vec<&Value> = if remember.is_object() {
        vec![remember]
    } else if let Some(arr) = remember.as_array() {
        if arr.iter().any(|v| !v.is_object()) {
            issues.push("remember must be a memory object or array of memory objects".to_string());
            return;
        }
        arr.iter().collect()
    } else {
        issues.push("remember must be a memory object or array of memory objects".to_string());
        return;
    };

    for item in items {
        if let Some(id) = item.get("id") {
            if !id.as_str().is_some_and(|s| !s.trim().is_empty()) {
                issues.push("remember.id must be a non-empty string".to_string());
            } else if id.as_str().unwrap().trim().starts_with("dream:") {
                issues.push("remember.id cannot start with reserved prefix 'dream:'".to_string());
            }
        }
        if item.get("kind").is_some_and(|v| {
            !v.as_str()
                .is_some_and(|s| VALID_REMEMBER_KINDS.contains(&s.trim()))
        }) {
            issues.push("remember.kind must be detailed, footnote, or dream".to_string());
        }
        if !item
            .get("summary")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
        {
            issues.push("remember.summary must be a non-empty string".to_string());
        }
        let cues = item.get("cues");
        let has_cues = cues
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
            || cues.and_then(Value::as_array).is_some_and(|a| {
                a.iter()
                    .any(|v| v.as_str().is_some_and(|s| !s.trim().is_empty()))
            });
        if !has_cues {
            issues.push("remember.cues must include at least one recall cue".to_string());
        }
    }
}

fn extract_json_object(text: &str) -> Option<Map<String, Value>> {
    let trimmed = text.trim();
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) {
        return Some(map);
    }

    if let Some(fenced) = extract_fenced_block(trimmed) {
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(fenced) {
            return Some(map);
        }
    }

    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    if end > start {
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&trimmed[start..=end]) {
            return Some(map);
        }
    }
    None
}

fn extract_fenced_block(text: &str) -> Option<&str> {
    let open = text.find("```")?;
    let after_open = &text[open + 3..];
    let body_start = after_open.find('\n').map(|i| i + 1).unwrap_or(0);
    let rest = &after_open[body_start..];
    let close = rest.find("```")?;
    Some(rest[..close].trim())
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_word_phrase(haystack: &str, needle: &str, require_end_boundary: bool) -> bool {
    let bytes = haystack.as_bytes();
    let nlen = needle.len();
    let mut offset = 0;
    while let Some(rel) = haystack[offset..].find(needle) {
        let start = offset + rel;
        let end = start + nlen;
        let start_ok = start == 0 || !is_word_byte(bytes[start - 1]);
        let end_ok = !require_end_boundary || end == bytes.len() || !is_word_byte(bytes[end]);
        if start_ok && end_ok {
            return true;
        }
        offset = start + 1;
    }
    false
}

fn tokenize_words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() && ch != '_' {
            for lower in ch.to_lowercase() {
                current.push(lower);
            }
        } else if !current.is_empty() {
            words.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

fn repeated_reply_phrase(recent: &[String], reply: &str) -> Option<String> {
    let words = tokenize_words(reply);
    if words.len() < 7 {
        return None;
    }
    let phrases: HashSet<String> = words.windows(7).map(|w| w.join(" ")).collect();
    for previous in recent {
        let old = tokenize_words(previous);
        for window in old.windows(7) {
            let phrase = window.join(" ");
            if phrases.contains(&phrase) {
                return Some(phrase);
            }
        }
    }
    None
}

fn extract_leading_stage_opener(reply: &str) -> Option<String> {
    let trimmed = reply.trim_start();
    let rest = trimmed.strip_prefix('*')?;
    let end = rest.find('*')?;
    let inner = &rest[..end];
    if inner.is_empty() || inner.len() > 120 || inner.contains('\n') {
        return None;
    }
    let normalized = inner
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    Some(format!("*{normalized}*"))
}

fn repeated_reply_opener(recent: &[String], reply: &str) -> Option<String> {
    let opener = extract_leading_stage_opener(reply)?;
    let start = recent.len().saturating_sub(3);
    let matches = recent[start..]
        .iter()
        .filter(|prev| extract_leading_stage_opener(prev).as_deref() == Some(opener.as_str()))
        .count();
    if matches >= 2 {
        Some(opener)
    } else {
        None
    }
}

fn consistency_violation(request: &Value, reply: &str) -> Option<&'static str> {
    let lowered = reply.to_lowercase();
    if SYSTEM_TERMS.iter().any(|term| lowered.contains(term)) {
        return Some("off_page_matrix");
    }

    let source = request.get("dynamic_turn").unwrap_or(request);
    let snap = source.pointer("/tick/psychosomatic_snapshot");
    let body = snap
        .and_then(|v| v.get("autonomic_state"))
        .or_else(|| source.get("body"));
    let stress = body
        .and_then(|v| v.get("stress"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let arousal = body
        .and_then(|v| v.get("arousal"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let reactive = body
        .and_then(|v| v.get("cognitive_regime"))
        .and_then(Value::as_str)
        == Some("reactive")
        || body
            .and_then(|v| v.get("autonomic_surge"))
            .and_then(Value::as_bool)
            .unwrap_or(false)
        || stress >= 40.0
        || arousal >= 40.0;

    if reactive {
        const CONCESSIONS: &[&str] = &[
            "you're right",
            "you are right",
            "i was wrong",
            "fair enough",
            "i concede",
            "you convinced me",
            "i see your point",
            "that makes sense",
            "i'll do what you say",
            "ill do what you say",
            "i'll do what you want",
            "ill do what you want",
            "i'll go along with it",
            "ill go along with it",
            "i'll go along with you",
            "ill go along with you",
            "i'll go along with that",
            "ill go along with that",
            "i'll change my mind",
            "ill change my mind",
        ];
        if CONCESSIONS
            .iter()
            .any(|p| contains_word_phrase(&lowered, p, true))
        {
            return Some("reactive_anti_concession");
        }
    }

    let affect = snap.and_then(|v| v.get("affective_state"));
    let emotions = affect
        .and_then(|v| v.get("emotions"))
        .and_then(Value::as_object)
        .or_else(|| source.get("emotions").and_then(Value::as_object));
    let dominant = emotions
        .and_then(|m| {
            m.iter()
                .filter_map(|(k, v)| v.as_f64().map(|n| (k.as_str(), n)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
        })
        .or_else(|| {
            affect.and_then(|v| {
                Some((
                    v.get("primary_emotion")?.as_str()?,
                    v.get("emotional_intensity")?.as_f64()?,
                ))
            })
        });

    if let Some((emotion, intensity)) = dominant {
        if intensity >= 70.0 {
            const SADNESS_PHRASES: &[&str] = &[
                "i'm devastated",
                "i am devastated",
                "i'm heartbroken",
                "i am heartbroken",
                "i'm crushed",
                "i am crushed",
                "i'm gutted",
                "i am gutted",
            ];
            const JOY_PHRASES: &[&str] = &[
                "i'm overjoyed",
                "i am overjoyed",
                "i'm ecstatic",
                "i am ecstatic",
                "i'm delighted",
                "i am delighted",
                "i'm thrilled",
                "i am thrilled",
                "i'm over the moon",
                "i am over the moon",
                "what a joy",
                "what a great day",
                "what a wonderful surprise",
            ];
            if emotion == "joy"
                && SADNESS_PHRASES
                    .iter()
                    .any(|p| contains_word_phrase(&lowered, p, true))
            {
                return Some("emotion_contradiction");
            }
            if matches!(emotion, "sadness" | "alarm" | "fear")
                && JOY_PHRASES
                    .iter()
                    .any(|p| contains_word_phrase(&lowered, p, true))
            {
                return Some("emotion_contradiction");
            }
        }
    }
    None
}
