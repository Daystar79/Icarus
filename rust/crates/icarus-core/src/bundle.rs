//! Portable character bundle layout and validation helpers.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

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

    /// Validates that required bundle files exist and are readable, and checks
    /// any configured optional GGUF model/LoRA paths.
    pub fn validate(&self) -> BundleValidationReport {
        let mut missing_required = Vec::new();
        let mut errors = Vec::new();
        let mut warnings = Vec::new();

        if self.character_id.trim().is_empty() {
            errors.push("character_id must not be empty".to_string());
        }

        for (label, path) in [
            ("character card", &self.card_path),
            ("character log", &self.log_path),
            ("runtime SQLite database", &self.runtime_db_path),
        ] {
            if !path.is_file() {
                missing_required.push(path.clone());
                errors.push(format!("Missing required {label}: {}", path.display()));
            } else if let Err(err) = check_readable(path) {
                errors.push(format!("Unreadable {label} ({}): {err}", path.display()));
            }
        }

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
            missing_required,
            errors,
            warnings,
        }
    }
}

fn check_readable(path: &Path) -> std::io::Result<()> {
    let _file = fs::File::open(path)?;
    Ok(())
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
    if let Err(err) = check_readable(path) {
        errors.push(format!("Unreadable {label} ({}): {err}", path.display()));
        return;
    }
    if path.extension().and_then(|e| e.to_str()) != Some("gguf") {
        warnings.push(format!(
            "Configured {label} does not have a .gguf extension: {}",
            path.display()
        ));
    }
    if let Ok(meta) = fs::metadata(path) {
        if meta.len() == 0 {
            errors.push(format!("Configured {label} is empty: {}", path.display()));
        }
    }
}
