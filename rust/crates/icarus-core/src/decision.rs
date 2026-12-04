//! `[THINK]` splitting, JSON extraction, and `golem_loop.resolve()` decision validation.
//!
//! Mirrors the reference Python implementation in `icarus/decision.py`.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const ALLOWED_DECISION_KEYS: &[&str] = &[
    "id",
    "character_id",
    "action",
    "outcome",
    "reply",
    "appraisal",
    "experience",
    "activity",
    "goal_events",
    "motivation_events",
    "plans",
    "learning",
    "remember",
    "dialect",
    "dream",
    "notebook",
];

pub const VALID_APPRAISAL_KEYS: &[&str] =
    &["interest", "attraction", "disgust", "unease", "uncertainty"];

pub const VALID_ACTIVITY_OPS: &[&str] = &["start", "complete", "extend", "interrupt", "resume"];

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
    ("cognitive bias", true),
    ("arbitration_status", true),
    ("bypassed_reactive", true),
    ("mask_strain", true),
    ("mask strain", true),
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
    ("mask_fracture", true),
    ("autonomic_surge", true),
    ("internal_friction", true),
    ("salience", true),
    ("somatic_map", true),
    ("priority_arbitration", true),
    ("sensory_tunneling", true),
    ("defense_posture", true),
    ("relational_momentum", true),
    ("psychosomatic", true),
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
    /// Live pending Golem request, used for consistency checks when supplied.
    pub request_payload: Option<&'a Value>,
    /// Recent rendered replies used to detect repeated phrasing.
    pub recent_replies: Option<&'a [String]>,
    /// Require dialogue for incoming events.
    pub require_reply: bool,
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

/// Mirrors `golem_loop.copied_card_field`: flags 8+ consecutive words copied from `identity_anchor`.
pub fn check_copied_anchor_words(identity_anchor: &Value, reply: &str) -> Option<String> {
    let reply_words = tokenize_words(reply);
    if reply_words.len() < 8 {
        return None;
    }
    let reply_ngrams: HashSet<String> = reply_words.windows(8).map(|w| w.join(" ")).collect();

    let mut candidates: Vec<(String, &str)> = Vec::new();
    if let Some(obj) = identity_anchor.as_object() {
        for key in ["cognitive_bias", "cognitive_gift"] {
            if let Some(val) = obj.get(key).and_then(Value::as_str) {
                candidates.push((key.to_string(), val));
            }
        }
        if let Some(voice) = obj.get("voice").and_then(Value::as_object) {
            for (k, v) in voice {
                if let Some(s) = v.as_str() {
                    candidates.push((format!("voice.{k}"), s));
                }
            }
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

/// Parses and validates raw SLM output against the `golem_loop.resolve()` contract.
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

    match obj.get("id").and_then(Value::as_str) {
        Some(id) if id == opts.expected_event_id => {}
        other => {
            issues.push(format!(
                "Decision id {other:?} does not match expected {:?}",
                opts.expected_event_id
            ));
        }
    }

    let mut unknown: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !ALLOWED_DECISION_KEYS.contains(k))
        .collect();
    unknown.sort_unstable();
    if !unknown.is_empty() {
        issues.push(format!("Unexpected decision keys: {}", unknown.join(", ")));
    }

    for text_key in ["action", "outcome", "reply"] {
        if let Some(val) = obj.get(text_key) {
            if !val.is_string() {
                issues.push(format!("{text_key} must be a string"));
            }
        }
    }

    if let Some(appraisal_val) = obj.get("appraisal") {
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

    let mut activity_op: Option<String> = None;
    if let Some(activity_val) = obj.get("activity") {
        match activity_val.as_object() {
            None => issues.push("activity must be an object".to_string()),
            Some(activity) => {
                let op = activity.get("op").and_then(Value::as_str);
                match op {
                    Some(valid_op) if VALID_ACTIVITY_OPS.contains(&valid_op) => {
                        activity_op = Some(valid_op.to_string());
                    }
                    other => issues.push(format!("Invalid activity.op: {other:?}")),
                }
            }
        }
    }

    if let Some(exp_val) = obj.get("experience") {
        match exp_val.as_object() {
            None => issues.push("experience must be an object".to_string()),
            Some(experience) => {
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
                if activity_op.as_deref() == Some("start") {
                    let has_food = experience.contains_key("food_intake")
                        || stimulus_obj
                            .map(|s| s.contains_key("food_intake"))
                            .unwrap_or(false);
                    if has_food {
                        issues.push(
                            "food_intake must not be set when activity.op is 'start'".to_string(),
                        );
                    }
                }
                if obj.contains_key("appraisal") && experience.contains_key("appraisal") {
                    issues.push(
                        "Supply appraisal once, not in both top-level and experience".to_string(),
                    );
                }
            }
        }
    }

    if let Some(goal_events_val) = obj.get("goal_events") {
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
        if let Some(events) = goal_events_val.as_object() {
            for (id, change) in events {
                if id.trim().is_empty() || !change.is_object() {
                    issues.push(
                        "each goal_events entry must map a non-empty goal ID to an object"
                            .to_string(),
                    );
                    continue;
                }
                let change = change.as_object().unwrap();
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
        } else {
            issues.push("goal_events must be an object keyed by goal ID".to_string());
        }
    }

    if let Some(motivation_events_val) = obj.get("motivation_events") {
        if let Some(events) = motivation_events_val.as_object() {
            let keys = ["reason", "strength", "status", "evidence"];
            let statuses = ["active", "dormant", "abandoned"];
            for (id, change) in events {
                let Some(change) = change.as_object() else {
                    issues.push(
                        "each motivation_events entry must map a non-empty ID to an object"
                            .to_string(),
                    );
                    continue;
                };
                if id.trim().is_empty() {
                    issues.push(
                        "each motivation_events entry must map a non-empty ID to an object"
                            .to_string(),
                    );
                }
                if change.keys().any(|k| !keys.contains(&k.as_str())) {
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
        } else {
            issues.push("motivation_events must be an object keyed by motivation ID".to_string());
        }
    }

    if let Some(plans_val) = obj.get("plans") {
        match plans_val.as_array() {
            Some(arr) if arr.iter().all(Value::is_object) => {}
            _ => issues.push("plans must be an array of objects".to_string()),
        }
    }

    if let Some(learning_val) = obj.get("learning") {
        match learning_val.as_object() {
            None => issues.push("learning must be an object".to_string()),
            Some(learning) => {
                let valid_topic = learning
                    .get("topic")
                    .and_then(Value::as_str)
                    .map(|s| !s.trim().is_empty())
                    .unwrap_or(false);
                if !valid_topic {
                    issues.push("learning.topic must be a non-empty string".to_string());
                }
                let valid_obs = learning
                    .get("observation")
                    .and_then(Value::as_str)
                    .map(|s| !s.trim().is_empty())
                    .unwrap_or(false);
                if !valid_obs {
                    issues.push("learning.observation must be a non-empty string".to_string());
                }
                if let Some(sources) = learning.get("sources") {
                    match sources.as_array() {
                        Some(arr) if arr.iter().all(Value::is_string) => {}
                        _ => {
                            issues.push("learning.sources must be an array of strings".to_string())
                        }
                    }
                }
            }
        }
    }

    if let Some(remember) = obj.get("remember") {
        let items: Vec<&Value> = if remember.is_object() {
            vec![remember]
        } else if let Some(a) = remember.as_array() {
            a.iter().collect()
        } else {
            vec![]
        };
        if items.is_empty() && !(remember.as_array().is_some_and(Vec::is_empty)) {
            issues.push("remember must be a memory object or array of memory objects".to_string());
        }
        if remember
            .as_array()
            .is_some_and(|a| a.iter().any(|v| !v.is_object()))
        {
            issues.push("remember must be a memory object or array of memory objects".to_string());
        }
        for item in items {
            if let Some(id) = item.get("id") {
                if !id.as_str().is_some_and(|s| !s.trim().is_empty()) {
                    issues.push("remember.id must be a non-empty string".to_string());
                } else if id.as_str().unwrap().trim().starts_with("dream:") {
                    issues
                        .push("remember.id cannot start with reserved prefix 'dream:'".to_string());
                }
            }
            if item.get("kind").is_some_and(|v| {
                !v.as_str()
                    .is_some_and(|s| ["detailed", "footnote", "dream"].contains(&s.trim()))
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
        }
        if let Some(request) = opts.request_payload {
            if let Some(reason) = consistency_violation(request, reply) {
                issues.push(format!("reply violates character consistency ({reason})"));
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
        if ch.is_ascii_alphanumeric() || ch == '\'' {
            current.push(ch.to_ascii_lowercase());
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

fn consistency_violation(request: &Value, reply: &str) -> Option<&'static str> {
    let lowered = reply.to_lowercase();
    const SYSTEM_TERMS: &[&str] = &[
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
    if reactive
        && [
            "you're right",
            "you are right",
            "i was wrong",
            "fair enough",
            "i concede",
            "you convinced me",
            "i see your point",
            "that makes sense",
        ]
        .iter()
        .any(|p| lowered.contains(p))
    {
        return Some("reactive_anti_concession");
    }
    let affect = snap.and_then(|v| v.get("affective_state"));
    let emotions = affect
        .and_then(|v| v.get("emotions"))
        .and_then(Value::as_object);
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
        if intensity >= 70.0
            && emotion == "joy"
            && [
                "i'm devastated",
                "i am devastated",
                "heartbroken",
                "crushed",
                "gutted",
            ]
            .iter()
            .any(|p| lowered.contains(p))
        {
            return Some("emotion_contradiction");
        }
        if intensity >= 70.0
            && emotion == "sadness"
            && [
                "i'm ecstatic",
                "i am ecstatic",
                "delighted",
                "thrilled",
                "overjoyed",
            ]
            .iter()
            .any(|p| lowered.contains(p))
        {
            return Some("emotion_contradiction");
        }
    }
    None
}
