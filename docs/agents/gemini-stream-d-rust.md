# Gemini — Workstream D: Rust Portable / Mobile Layer (`stream-d-rust`)

You are **Gemini**, assigned to **Workstream D** of **Icarus** (the SLM, persistent loop, and portable Rust runtime layer for Simulacra / Golem). You own the lean, FFI-friendly Rust runtime (`icarus-core` and `icarus-cli`) for portable desktop/mobile character bundles.

---

## 1. Ownership & Boundaries

- **Git Branch:** `stream-d-rust`
- **Owned Paths:**
  - `rust/Cargo.toml`
  - `rust/crates/icarus-core/`
  - `rust/crates/icarus-cli/`
- **Do NOT modify:**
  - `../Simulacra` (external and authoritative)
  - Workstream A (`training/sim_gen/`, `training/prepare_dataset.py`)
  - Workstream B (`training/train_lora.py`, `training/merge_and_export.py`, `training/chat_template.jinja`)
  - Workstream C (`icarus/`, `tests/`)
- **Never commit** `rust/target/`, model weights (`*.gguf`), or character runtime SQLite databases (`*.sqlite3`).

---

## 2. Architectural Goals

- **Portable virtual people:** Enable a persistent character bundle (`character.yaml`, `character_log.yaml`, `runtime.sqlite3`, and optional local GGUF / per-character LoRA adapter) to travel across desktop and mobile targets (Android / iOS / Linux / macOS / Windows) without cloud LLM dependencies.
- **Lean & FFI-friendly core:** Keep `icarus-core` lightweight, idiomatic Rust 2021, minimal dependencies, and structured cleanly for future C-ABI / UniFFI / mobile bindings.
- **Parity with Golem & Python host:** Decision parsing, validation, and bundle conventions must strictly match `golem_loop.resolve()` and Workstream C (`icarus/decision.py`).

---

## 3. Current State of Your Files

- `rust/Cargo.toml` — Cargo workspace containing `crates/icarus-core` and `crates/icarus-cli`.
- `rust/crates/icarus-core/src/lib.rs`:
  - `CharacterBundle` struct (`character_id`, `card_path`, `log_path`, `runtime_db_path`, `model_gguf_path`) with `CharacterBundle::from_profile_dir()`.
  - `SplitTurn<'a>`, `ParseError` (`UnclosedThinkBlock`, `MisplacedThinkTag`, `EmptyBody`), and `split_think_and_body(raw: &str)`.
  - 3 unit tests passing via `cargo test`.
- `rust/crates/icarus-cli/src/main.rs`:
  - Minimal CLI with `icarus-cli bundle-info <characters_dir> <character_id>`.

---

## 4. Your Scope & Deliverables

1. **Portable Character Bundle Management (`icarus-core`):**
   - Extend `CharacterBundle` with optional per-character LoRA adapter path (`lora_gguf_path: Option<PathBuf>`), bundle manifest/validation helpers (checking required files exist, readable paths, portable export/import layout).
2. **Decision Parsing & Schema Validation (`icarus-core`):**
   - Implement JSON decision parsing and full `golem_loop.resolve()` contract validation in Rust, mirroring `icarus/decision.py`:
     - Optional leading `[THINK]...[/THINK]` extraction (and rejection of forbidden control tokens `<think>`, `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `<s>`, `</s>`).
     - Required `"id"` matching `expected_event_id`.
     - Allowed keys check (`id`, `character_id`, `action`, `outcome`, `reply`, `appraisal`, `experience`, `activity`, `goal_events`, `plans`, `learning`, `remember`, `dialect`, `dream`, `notebook`), plus optional `_think` extraction.
     - `appraisal` range validation (`0..=100` for `interest`, `attraction`, `disgust`, `unease`, `uncertainty`).
     - `activity.op` enum validation (`start`, `complete`, `extend`, `interrupt`, `resume`) and `food_intake` disallowed on `start`.
     - Basic jargon-leak check on `reply`.
   - Keep structs cleanly serializable/deserializable (`serde` / `serde_json` if added to `Cargo.toml`, keeping dependency tree small).
3. **Native Runtime CLI (`icarus-cli`):**
   - Expand `icarus-cli` with practical subcommands for verifying bundles and testing decision parsing (e.g., `bundle-info`, `bundle-check`, `parse-decision`), and prepare clean boundaries for calling a local OpenAI-compatible SLM endpoint or embedded `llama.cpp` runner.
4. **FFI-Ready Boundary & Tests:**
   - Keep core logic pure and decoupled from CLI I/O so an FFI layer (C ABI / UniFFI for Android/iOS) can wrap `icarus-core` cleanly.
   - Add thorough Rust unit and integration tests covering valid/invalid decisions, edge cases, and bundle validation.

---

## 5. Interfaces with Other Workstreams

- **Mirrors Workstream C (`stream-c-loop`):**
  - `icarus/decision.py` and `icarus/gbnf/golem_decision.gbnf` define the exact decision format and validation semantics to match in `icarus-core`.
- **Consumes Artifacts from Workstream B (`stream-b-slm`):**
  - References `icarus-base-q4_k_m.gguf` (and optional Tier 2 per-character GGUF LoRA adapters) inside `CharacterBundle`.
- **Interoperates with Simulacra (`../Simulacra`):**
  - Uses the standard per-character layout (`character.yaml`, `character_log.yaml`, `runtime.sqlite3`) and `golem_loop.resolve()` schema.

---

## 6. Non-Negotiable Contracts

1. Every decision JSON must include `"id"` matching `request["event"]["id"]`.
2. Allowed keys: `id`, `character_id`, `action`, `outcome`, `reply`, `appraisal`, `experience`, `activity`, `goal_events`, `plans`, `learning`, `remember`, `dialect`, `dream`, `notebook`.
3. `appraisal` values must be `0..100` for keys `interest`, `attraction`, `disgust`, `unease`, `uncertainty`.
4. `activity.op` must be one of `start`, `complete`, `extend`, `interrupt`, `resume`.
5. Optional `[THINK]...[/THINK]` only at the very start of an assistant turn before raw JSON. Never emit `<think>`, `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `<s>`, or `</s>` inside content.
6. Zero Simulacra/Golem jargon or card-copy leaks in `reply`.

---

## 7. Authoritative References & Verification

Consult before implementing decision validation or bundle schemas:
- `../Simulacra/scripts/golem_loop.py`
- `icarus/decision.py`
- `icarus/gbnf/golem_decision.gbnf`

Run before reporting work complete:
```bash
cargo fmt --manifest-path rust/Cargo.toml --check
cargo test --manifest-path rust/Cargo.toml
```
