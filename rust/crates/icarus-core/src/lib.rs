//! Core portable runtime types and helpers for Icarus.
//!
//! Designed to stay lightweight and FFI-friendly so virtual people (character card,
//! durable log, Golem SQLite state, and local SLM config) can travel across desktop
//! and mobile targets without depending on cloud LLMs.

use std::path::PathBuf;

/// Portable on-disk bundle representing one persistent virtual person.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterBundle {
    pub character_id: String,
    pub card_path: PathBuf,
    pub log_path: PathBuf,
    pub runtime_db_path: PathBuf,
    pub model_gguf_path: Option<PathBuf>,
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
        }
    }
}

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

/// Extracts an optional leading `[THINK]...[/THINK]` block from raw SLM output.
pub fn split_think_and_body(raw: &str) -> Result<SplitTurn<'_>, ParseError> {
    let trimmed = raw.trim();
    if let Some(after_open) = trimmed.strip_prefix("[THINK]") {
        let Some(end_idx) = after_open.find("[/THINK]") else {
            return Err(ParseError::UnclosedThinkBlock);
        };
        let think = after_open[..end_idx].trim();
        let body = after_open[end_idx + "[/THINK]".len()..].trim();
        if body.contains("[THINK]") || body.contains("[/THINK]") {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_leading_think_and_json_body() {
        let raw = "[THINK]keep it brief[/THINK]\n{\"id\":\"evt_1\",\"reply\":\"No.\"}";
        let split = split_think_and_body(raw).expect("valid split");
        assert_eq!(split.think, Some("keep it brief"));
        assert_eq!(split.body, "{\"id\":\"evt_1\",\"reply\":\"No.\"}");
    }

    #[test]
    fn rejects_unclosed_think_block() {
        let raw = "[THINK]missing close {\"id\":\"evt_1\"}";
        assert_eq!(split_think_and_body(raw), Err(ParseError::UnclosedThinkBlock));
    }

    #[test]
    fn builds_standard_character_bundle_paths() {
        let bundle = CharacterBundle::from_profile_dir("/srv/characters", "talia");
        assert_eq!(bundle.character_id, "talia");
        assert_eq!(bundle.card_path, PathBuf::from("/srv/characters/talia/character.yaml"));
        assert_eq!(bundle.log_path, PathBuf::from("/srv/characters/talia/character_log.yaml"));
        assert_eq!(bundle.runtime_db_path, PathBuf::from("/srv/characters/talia/runtime.sqlite3"));
    }
}
