//! Portable character bundle layout and validation helpers.
//!
//! Keeps `icarus-core` lean and FFI-friendly (zero YAML/SQLite C dependencies)
//! while verifying required files, `character_id` consistency between
//! `character.yaml` and `character_log.yaml`, SQLite 3 headers, and GGUF magic.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Magic 4-byte header required at the start of every valid GGUF file.
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";

/// Magic 16-byte header required at the start of every valid SQLite 3 database.
pub const SQLITE3_MAGIC: &[u8; 16] = b"SQLite format 3\0";

/// Portable on-disk bundle representing one persistent virtual person.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharacterBundle {
    pub character_id: String,
    pub card_path: PathBuf,
    pub log_path: PathBuf,
    pub runtime_db_path: PathBuf,
    pub model_gguf_path: Option<PathBuf>,
    pub lora_gguf_path: Option<PathBuf>,
}

/// Validation report for a portable [`CharacterBundle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleValidationReport {
    pub valid: bool,
    pub character_id: String,
    pub card_character_id: Option<String>,
    pub log_character_id: Option<String>,
    pub missing_required: Vec<PathBuf>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

impl CharacterBundle {
    /// Constructs the standard Simulacra/Icarus per-character layout inside `root_dir`.
    pub fn from_profile_dir(root_dir: impl Into<PathBuf>, character_id: impl Into<String>) -> Self {
        let character_id = character_id.into();
        let dir = root_dir.into().join(&character_id);
        Self {
            character_id,
            card_path: dir.join("character.yaml"),
            log_path: dir.join("character_log.yaml"),
            runtime_db_path: dir.join("runtime.sqlite3"),
            model_gguf_path: None,
            lora_gguf_path: None,
        }
    }

    /// Attaches a shared or dedicated base GGUF model path to the bundle.
    pub fn with_model_gguf(mut self, path: impl Into<PathBuf>) -> Self {
        self.model_gguf_path = Some(path.into());
        self
    }

    /// Attaches an optional Tier 2 per-character GGUF LoRA adapter path to the bundle.
    pub fn with_lora_gguf(mut self, path: impl Into<PathBuf>) -> Self {
        self.lora_gguf_path = Some(path.into());
        self
    }

    /// Discovers conventional local GGUF files (`model.gguf`, `lora.gguf`) in the
    /// bundle directory if not already explicitly configured.
    pub fn discover_local_gguf(mut self) -> Self {
        if let Some(dir) = self.card_path.parent() {
            if self.model_gguf_path.is_none() {
                let candidate = dir.join("model.gguf");
                if candidate.is_file() {
                    self.model_gguf_path = Some(candidate);
                }
            }
            if self.lora_gguf_path.is_none() {
                let candidate = dir.join("lora.gguf");
                if candidate.is_file() {
                    self.lora_gguf_path = Some(candidate);
                }
            }
        }
        self
    }

    /// Validates required bundle files, card/log `character_id` consistency,
    /// SQLite 3 database header, and any configured optional GGUF files.
    pub fn validate(&self) -> BundleValidationReport {
        let mut missing_required = Vec::new();
        let mut errors = Vec::new();
        let mut warnings = Vec::new();
        let mut card_character_id = None;
        let mut log_character_id = None;

        if !is_valid_character_id(&self.character_id) {
            errors.push(format!(
                "Invalid character_id {:?}: must match [a-z0-9][a-z0-9_-]*",
                self.character_id
            ));
        }

        // 1. Validate character.yaml
        if !self.card_path.is_file() {
            missing_required.push(self.card_path.clone());
            errors.push(format!(
                "Missing required character card: {}",
                self.card_path.display()
            ));
        } else {
            match fs::read_to_string(&self.card_path) {
                Err(err) => errors.push(format!(
                    "Unreadable character card ({}): {err}",
                    self.card_path.display()
                )),
                Ok(text) => {
                    if text.trim().is_empty() {
                        errors.push(format!(
                            "Character card is empty: {}",
                            self.card_path.display()
                        ));
                    } else {
                        card_character_id = extract_card_identity(&text);
                        match &card_character_id {
                            Some(cid) if cid != &self.character_id => {
                                errors.push(format!(
                                    "Card character_id {:?} does not match bundle character_id {:?}",
                                    cid, self.character_id
                                ));
                            }
                            None => {
                                warnings.push(format!(
                                    "Character card ({}) does not declare character_id, call_name, or name",
                                    self.card_path.display()
                                ));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        // 2. Validate character_log.yaml and cross-check character_id with card and bundle.
        if !self.log_path.is_file() {
            missing_required.push(self.log_path.clone());
            errors.push(format!(
                "Missing required character log: {}",
                self.log_path.display()
            ));
        } else {
            match fs::read_to_string(&self.log_path) {
                Err(err) => errors.push(format!(
                    "Unreadable character log ({}): {err}",
                    self.log_path.display()
                )),
                Ok(text) => {
                    if text.trim().is_empty() {
                        errors.push(format!(
                            "Character log is empty: {}",
                            self.log_path.display()
                        ));
                    } else {
                        log_character_id = extract_yaml_scalar(&text, "character_id");
                        match &log_character_id {
                            None => {
                                errors.push(format!(
                                    "Durable log ({}) must declare character_id: {}",
                                    self.log_path.display(),
                                    self.character_id
                                ));
                            }
                            Some(lid) => {
                                if lid != &self.character_id {
                                    errors.push(format!(
                                        "Log character_id {:?} does not match bundle character_id {:?}",
                                        lid, self.character_id
                                    ));
                                }
                                if let Some(cid) = &card_character_id {
                                    if cid != lid {
                                        errors.push(format!(
                                            "character_id mismatch between character.yaml ({cid:?}) and character_log.yaml ({lid:?})"
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Validate runtime.sqlite3
        if !self.runtime_db_path.is_file() {
            missing_required.push(self.runtime_db_path.clone());
            errors.push(format!(
                "Missing required runtime SQLite database: {}",
                self.runtime_db_path.display()
            ));
        } else {
            validate_magic_file(
                "runtime SQLite database",
                &self.runtime_db_path,
                SQLITE3_MAGIC,
                "SQLite format 3",
                &mut errors,
            );
        }

        // 4. Validate optional GGUF files.
        if let Some(model_path) = &self.model_gguf_path {
            validate_optional_gguf("model GGUF", model_path, &mut errors, &mut warnings);
        } else {
            warnings.push(
                "No model_gguf_path configured; host must supply a shared Tier 1 GGUF or SLM endpoint"
                    .to_string(),
            );
        }

        if let Some(lora_path) = &self.lora_gguf_path {
            validate_optional_gguf("LoRA GGUF", lora_path, &mut errors, &mut warnings);
        }

        BundleValidationReport {
            valid: errors.is_empty(),
            character_id: self.character_id.clone(),
            card_character_id,
            log_character_id,
            missing_required,
            errors,
            warnings,
        }
    }
}

/// Validates that `character_id` matches Simulacra's `[a-z0-9][a-z0-9_-]*` rule.
pub fn is_valid_character_id(id: &str) -> bool {
    let mut chars = id.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return false;
    }
    chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

/// Extracts the character identity from `character.yaml`, mirroring Simulacra's
/// `card.get("character_id") or (card.get("call_name") or card.get("name") or "").lower()`.
pub fn extract_card_identity(yaml_text: &str) -> Option<String> {
    if let Some(cid) = extract_yaml_scalar(yaml_text, "character_id") {
        return Some(cid);
    }
    if let Some(call_name) = extract_yaml_scalar(yaml_text, "call_name") {
        return Some(call_name.to_lowercase());
    }
    extract_yaml_scalar(yaml_text, "name").map(|n| n.to_lowercase())
}

/// Extracts a top-level scalar string value for `key` from simple YAML text without
/// pulling in a full YAML parser crate.
pub fn extract_yaml_scalar(yaml_text: &str, key: &str) -> Option<String> {
    for raw_line in yaml_text.lines() {
        // Ignore indented lines (nested mappings), empty lines, comments, and doc markers.
        if raw_line.is_empty()
            || raw_line.starts_with(' ')
            || raw_line.starts_with('\t')
            || raw_line.starts_with('#')
            || raw_line.starts_with("---")
            || raw_line.starts_with("...")
        {
            continue;
        }
        let Some((lhs, rhs)) = raw_line.split_once(':') else {
            continue;
        };
        if lhs.trim() != key {
            continue;
        }
        let val = parse_yaml_scalar_value(rhs)?;
        if !val.is_empty() {
            return Some(val);
        }
    }
    None
}

fn parse_yaml_scalar_value(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix('"') {
        let end = rest.find('"')?;
        return Some(rest[..end].trim().to_string());
    }
    if let Some(rest) = trimmed.strip_prefix('\'') {
        let end = rest.find('\'')?;
        return Some(rest[..end].trim().to_string());
    }
    // Unquoted scalar: strip optional inline comment (` #...`).
    let without_comment = match trimmed.find(" #") {
        Some(idx) => &trimmed[..idx],
        None => trimmed,
    };
    let clean = without_comment.trim();
    if clean.is_empty() || matches!(clean, "null" | "~" | "Null" | "NULL") {
        return None;
    }
    Some(clean.to_string())
}

fn validate_magic_file(
    label: &str,
    path: &Path,
    expected_magic: &[u8],
    magic_name: &str,
    errors: &mut Vec<String>,
) {
    let mut file = match fs::File::open(path) {
        Ok(f) => f,
        Err(err) => {
            errors.push(format!("Unreadable {label} ({}): {err}", path.display()));
            return;
        }
    };
    let mut header = vec![0u8; expected_magic.len()];
    match file.read(&mut header) {
        Ok(0) => {
            errors.push(format!("{label} is empty: {}", path.display()));
        }
        Ok(n) if n < expected_magic.len() || &header[..expected_magic.len()] != expected_magic => {
            errors.push(format!(
                "{label} does not start with valid {magic_name} magic header: {}",
                path.display()
            ));
        }
        Ok(_) => {}
        Err(err) => {
            errors.push(format!(
                "Failed reading {label} ({}): {err}",
                path.display()
            ));
        }
    }
}

fn validate_optional_gguf(
    label: &str,
    path: &Path,
    errors: &mut Vec<String>,
    warnings: &mut Vec<String>,
) {
    if !path.is_file() {
        errors.push(format!("Configured {label} not found: {}", path.display()));
        return;
    }
    if path.extension().and_then(|e| e.to_str()) != Some("gguf") {
        warnings.push(format!(
            "Configured {label} does not have a .gguf extension: {}",
            path.display()
        ));
    }
    validate_magic_file(label, path, GGUF_MAGIC, "GGUF", errors);
}
