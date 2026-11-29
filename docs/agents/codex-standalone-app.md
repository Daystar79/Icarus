# Codex — Self-Contained Icarus Host Application (`codex-standalone-app`)

You are **Codex**, tasked with building the **self-contained Icarus host application** — a native, server-free runtime that embeds the local SLM (`llama.cpp`), manages portable character bundles, drives the persistent Golem loop, and exposes clean FFI and sensory boundaries for desktop and mobile (Android/iOS).

---

## 1. Mission & Architectural Vision

- **Zero external LLM server:** Unlike the Phase 1 prototype (`icarus/loop_host.py` talking to `llama-server` or LM Studio over HTTP), the standalone application loads the local GGUF model (`icarus-base-q4_k_m.gguf`, ~2.0 GB) and optional Tier 2 per-character LoRA (`*.gguf`, ~40 MB) **directly in-process**.
- **Portable virtual people:** A user can move a single character folder (`character.yaml`, `character_log.yaml`, `runtime.sqlite3`, optional `lora.gguf`) between desktop and phone and resume the exact same person with no cloud dependencies.
- **Mind-body separation (non-negotiable):** Golem deterministically computes elapsed time, physiology, autonomic responses, memory recall, and cues. The embedded SLM (`decide(request)`) **never invents physiological numbers** — it reads the pending request and returns a valid `golem_loop.resolve()` JSON decision.
- **Simulacra is external and authoritative:** Reference `../Simulacra/scripts/golem_loop.py` and `../Simulacra/Framework/` as the source of truth. **Do not modify `../Simulacra`.**

---

## 2. Existing Foundation in This Repository

Build directly on top of what is already landed on `main`:

- **Rust Portable Core (`rust/crates/icarus-core/`):**
  - `src/bundle.rs` — `CharacterBundle` (`character_id`, `card_path`, `log_path`, `runtime_db_path`, `model_gguf_path`, `lora_gguf_path`), `discover_local_gguf()`, and `validate() -> BundleValidationReport`.
  - `src/decision.rs` — Full Rust mirror of `icarus/decision.py`: `[THINK]...[/THINK]` splitting, forbidden control token rejection, `golem_loop.resolve()` schema validation, jargon leak detection, and 8+ word card-copy detection.
  - `src/lib.rs` — FFI-ready `validate_decision_json(...)` JSON-in/JSON-out boundary.
- **Rust CLI (`rust/crates/icarus-cli/`):**
  - `src/main.rs` — `bundle-info`, `bundle-check`, and `parse-decision` subcommands.
- **Python Reference Loop & Grammar (`icarus/`):**
  - `icarus/decision.py` — Reference prompt builder (`SYSTEM_PROMPT_COMPACT`, `SYSTEM_PROMPT_FULL`), `compact_request()`, `remember` schema validation, and cross-turn anti-repetition (`check_repeated_reply_phrase`, 7+ word window).
  - `icarus/loop_host.py` — Reference retry loop (hard schema failures lower temperature; soft repetition failures raise temperature + `frequency_penalty`/`presence_penalty`, with final-attempt soft fallback so valid turns don't fail unnecessarily).
  - `icarus/gbnf/golem_decision.gbnf` — Single-line-safe `llama.cpp` GBNF grammar for optional `[THINK]...[/THINK]` + JSON object.
- **Training & Chat Template (`training/`):**
  - `training/chat_template.jinja` — Exact Mistral 3 chat template (`[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`, `[INST]...[/INST]`, `</s>`) required by `icarus-base-q4_k_m.gguf`.

---

## 3. Scope & Phased Deliverables

### Phase 1 — In-Process Inference Crate (`rust/crates/icarus-inference/`)
Replace the external `llama-server` process with an embedded `llama.cpp` engine:
1. **Model & LoRA Loading:**
   - Load Tier 1 base (`icarus-base-q4_k_m.gguf`) once and attach/hot-swap optional Tier 2 per-character LoRA adapters (`lora_gguf_path`) without reloading base weights.
   - Support GPU acceleration backends cleanly: **Vulkan** (Linux/Windows/Android), **HIP/ROCm** (AMD desktop — avoid dual-backend init when both ROCm & Vulkan are present by selecting one explicit device), **Metal** (macOS/iOS), with CPU fallback.
2. **Constrained Decoding & KV-Cache Reuse:**
   - Apply `icarus/gbnf/golem_decision.gbnf` directly via `llama.cpp` grammar sampler.
   - Format prompts using `training/chat_template.jinja` (or embedded GGUF chat template).
   - Implement KV-cache prefix retention for `static_prefix` (`split_cache=True`) so the character card + system prompt stay cached across turns (targeting >95% prefix reuse).
   - Expose sampling controls: `temperature`, `frequency_penalty` (default `0.4`), `presence_penalty` (default `0.4`), `repeat_penalty`, `max_tokens`, and stop tokens (`</s>`, `[INST]`, `[/INST]`).

### Phase 2 — Native Persistent Loop & Decision Orchestrator (`rust/crates/icarus-runtime/`)
1. **Decision Loop Parity:**
   - Port the retry loop from `icarus/loop_host.py`:
     - Extract `event.id`, `identity_anchor`, and recent replies from the Golem payload.
     - Validate via `icarus_core::parse_decision` (including `remember` object validation and 7+ word cross-turn phrase repetition check).
     - On hard schema errors: retry with lower temperature (`max(0.2, temp - 0.3)`) and validation feedback.
     - On soft repetition errors: retry with higher temperature (`+0.15`) and boosted `frequency_penalty`/`presence_penalty` (`+0.25`); accept on final attempt with a warning if all hard Golem contracts pass.
2. **Golem Engine Boundary:**
   - Define a clean `GolemEngine` trait (`wake_character`, `enqueue_incoming`, `enqueue_world`, `advance_idle`, `resolve`) so:
     - Desktop can bridge to `../Simulacra/scripts/golem_loop.py` during transition if needed, **and**
     - Native Rust (`rusqlite`) can own `runtime.sqlite3` directly for zero-Python desktop & Android/iOS builds, maintaining 100% schema compatibility with `../Simulacra/scripts/golem_loop.py`.
3. **Autonomous Heartbeat:**
   - Background scheduler for `idle` and `plan` wakes with graceful shutdown (`SIGINT`/`SIGTERM` on desktop, WorkManager/lifecycle hooks on Android) and structured logging.

### Phase 3 — Self-Contained Host Application & Mobile FFI
1. **FFI Layer (`rust/crates/icarus-ffi/`):**
   - Wrap `icarus-core` + `icarus-runtime` + `icarus-inference` with **UniFFI** (generating Kotlin bindings for Android and Swift bindings for iOS) without leaking CLI I/O into core crates.
2. **Desktop Host App (`icarus-cli` + optional lightweight desktop GUI):**
   - Expand `icarus-cli` to run `init`, `wake`, `chat`, and `daemon` **completely self-contained** against a `CharacterBundle` directory (`icarus-cli chat --bundle ./runtime/selene --model ./icarus-base-q4_k_m.gguf`).
   - Provide a clean local desktop UI shell (e.g., Tauri or native Rust UI) that opens a `CharacterBundle`, displays conversation turns (hiding `[THINK]` by default with an optional debug toggle), shows non-intrusive status/activity indicators, and allows switching characters/LoRAs.

### Phase 4 — Multimodal & Sensory Input Adapters (Clean Plugin Interfaces)
Design clean, opt-in adapter traits that translate real-world sensory streams into standard Golem `incoming` and `world` events **without breaking mind-body separation**:
1. **Audio Pipeline:**
   - `SpeechToText` trait (e.g., `whisper.cpp` / Android SpeechRecognizer) → emits `incoming` event with transcribed text.
   - `TextToSpeech` trait (e.g., Piper / Kokoro / Sherpa-ONNX) → speaks validated `decision.reply` only (never `[THINK]`).
2. **Imaging / Vision:**
   - `VisionAdapter` trait supporting either Ministral 3's 0.4B vision tower (`mmproj` GGUF in `llama.cpp`) or a lightweight local captioner → injects structured scene observations into `world` / `incoming` event context.
3. **Device & Environment Sensors → Golem `world` Stimuli:**
   - Map mobile/desktop sensors directly onto Golem's existing environmental fields:
     - Ambient light (lux) → `bright_light_exposure`
     - Microphone ambient dB → `noise_exposure`
     - Accelerometer / step counter → `exertion`
     - Ambient temperature / weather → `heat_exposure` / `cold_exposure`

---

## 4. Non-Negotiable Contracts & Invariants

1. **`golem_loop.resolve()` contract:**
   - Required `"id"` matching `request["event"]["id"]`.
   - Allowed keys: `id`, `character_id`, `action`, `outcome`, `reply`, `appraisal`, `experience`, `activity`, `goal_events`, `plans`, `learning`, `remember`, `dialect`, `dream`, `notebook`.
   - `appraisal` values in `0..=100` for `interest`, `attraction`, `disgust`, `unease`, `uncertainty` (no booleans, no duplicate in `experience`).
   - `activity.op` in `start`, `complete`, `extend`, `interrupt`, `resume`; never allow `food_intake` when `activity.op == "start"`.
   - `remember` must be a memory object or array of memory objects (`summary`, `cues`, valid `kind` in `detailed|footnote|dream`, no `dream:` prefix on `id`).
2. **`[THINK]` & control tokens:** Optional `[THINK]...[/THINK]` only once at the very start of a turn; never emit `<think>`, `</think>`, `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `[/SYSTEM_PROMPT]`, `<s>`, or `</s>`.
3. **Zero jargon or card-copy leaks in `reply`:** Never leak Simulacra/Golem internals (`polyvagal`, `Z1`–`Z6`, `mask_strain`, raw scores) or copy 8+ consecutive words from `identity_anchor` fields.
4. **Two-tier model & privacy hygiene:**
   - Never commit `*.gguf`, `*.safetensors`, `*.bin`, `*.sqlite3`, `runtime/`, `checkpoints/`, `merged_model/`, `rust/target/`, or `.env` secrets.
   - Keep canonical character databases/LoRAs strictly isolated from Tier 1 shared base weights.

---

## 5. Verification & Definition of Done

Before marking any phase complete, run from the `Icarus/` repository root:

```bash
# Rust formatting & tests
cargo fmt --all --manifest-path rust/Cargo.toml --check
cargo test --manifest-path rust/Cargo.toml

# Python regression tests (ensure parity with reference host)
python3 -m unittest discover -s tests -v
```

### Phase 1–3 End-to-End Smoke Test Target
- Launching the standalone binary with a `CharacterBundle` (`character.yaml`, `character_log.yaml`, `runtime.sqlite3`, `icarus-base-q4_k_m.gguf`, and optional `lora.gguf`) must:
  1. Load the model in-process (no external server running).
  2. Resolve an `incoming` chat turn and persist state back to `runtime.sqlite3`.
  3. Pass all `golem_loop.resolve()` schema, GBNF, jargon, card-copy, and anti-repetition checks.
  4. Handle graceful shutdown without corrupting `runtime.sqlite3`.
