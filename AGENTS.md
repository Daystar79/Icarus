# Icarus — Agent Guidelines & Workstream Map

This repository is **Icarus**: the SLM, Persistent Loop, and Rust portable runtime layer that binds **Simulacra** to a local Small Language Model so persistent virtual people are not limited to cloud LLMs and can travel with their people.

Different pieces of Icarus may be assigned to different AI agents. Follow the boundaries, contracts, and verification rules below so parallel workstreams integrate cleanly.

---

## 1. Architectural Boundaries (Read First)

- **Simulacra is external and authoritative.** It lives at `../Simulacra` (configurable via `SIMULACRA_PATH`). **Do not copy Simulacra into Icarus**, and **do not modify `../Simulacra`** unless explicitly instructed.
- **Mind-body separation:** Simulacra deterministically computes elapsed time, physiology (including the seven regulatory hormones), autonomic responses, memory recall, and cues. The SLM (`decide(request)`) **never invents physiological numbers** — it reads the pending request and returns a valid Simulacra `resolve()` JSON decision.
- **Target SLM:** Uncensored `mistralai/Ministral-3-3B-Base-2512` (pre-RLHF base model, Apache 2.0). Local base weights live outside Git at `../CustomModel/base_model/Ministral-3-3B-Base/` and ROCm `llama.cpp` at `../CustomModel/llama.cpp/` (override with `LLAMA_CPP_DIR`).
- **Two-tier model architecture (cast-agnostic base + optional per-character LoRA):**
  - **Tier 1 — Shared Icarus Base (`icarus-base-q4_k_m.gguf`):** Trained *strictly* on synthetic adult characters (e.g. Grok-generated Golem sessions) + clean Stage 0 replay. **Never include canonical cast logs/databases** (e.g., Talia, Selene, or book characters) in the shared base training set so no single character's voice or memories bleed into other cards.
  - **Tier 2 — Optional Per-Character Adapter / Dedicated Merge:** A dedicated single-character SLM or lightweight LoRA adapter (`--lora`) may be trained on top of the merged Icarus base using *only* that specific character's approved Golem database/logs, kept strictly separate from the shared base weights.
- **Host hardware (for training/quantization):** AMD Ryzen 7 5800XT + AMD Radeon RX 6800 XT (16GB VRAM, Navi 21 `gfx1030`, ROCm 6.2, `HSA_OVERRIDE_GFX_VERSION=10.3.0`).

---

## 2. Workstream Ownership Map

When assigned a task, stay scoped to your workstream's files and respect the interfaces between streams:

| Workstream | Assigned AI | Branch | Brief | Owned Paths | Responsibilities |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Data Ingestion & Roleplay Generation** | **Gemini (A1) + ChatGPT (A2) + Grok (A3)** | `stream-a-data` | `docs/agents/stream-a1-gemini-data.md`, `docs/agents/stream-a2-chatgpt-data.md`, `docs/agents/stream-a3-grok-data.md` | `training/sim_gen/`, `training/prepare_dataset.py`, `training/SIMULACRA_DATASET_PROMPT.md` | Generate multi-teacher synthetic adult roleplay episodes via `sim_arena.py` across disjoint scenario slices (`slices/scenarios_a1_gemini.jsonl`, `a2_chatgpt`, `a3_grok`); export Golem SQLite DBs (`export_golem_logs.py`, keeping canonical cast strictly separate from shared base training); validate & mix `sim_decide`, `sim_render_chat`, and Stage 0 replay. |
| **B. SLM Fine-Tuning & GGUF Export** | **Mistral** | `stream-b-slm` | `docs/agents/mistral-stream-b-slm.md` | `training/train_lora.py`, `training/merge_and_export.py`, `training/chat_template.jinja` | LoRA SFT on `Ministral-3-3B-Base-2512` with multi-turn assistant-only loss masking; audit Stage 0 replay to avoid re-introducing RLHF refusals; merge LoRA and quantize to `Q4_K_M` GGUF (~2.1 GB), plus optional Tier 2 per-character LoRA adapters. |
| **C. Python Persistent Loop & SLM Host** | **ChatGPT / Codex** | `stream-c-loop` | `docs/agents/chatgpt-codex-stream-c-loop.md` | `icarus/`, `tests/` | Bind `golem_loop.wake_character(db, decide, ...)` to local SLMs (`llama-server`, LM Studio) or OpenAI-compatible endpoints; maintain request compaction, `split_cache=True` KV-cache prefix support, GBNF grammar (`icarus/gbnf/golem_decision.gbnf`), `[THINK]` parsing, validation retries, and CLI (`init`, `wake`, `chat`, `daemon`). |
| **D. Rust Portable / Mobile Layer** | **Gemini** | `stream-d-rust` | `docs/agents/gemini-stream-d-rust.md` | `rust/Cargo.toml`, `rust/crates/icarus-core/`, `rust/crates/icarus-cli/` | Lightweight, FFI-friendly native runtime for portable character bundles (`character.yaml`, `character_log.yaml`, `runtime.sqlite3`, GGUF), decision parsing, and desktop/mobile execution without cloud dependencies. |

---

## 3. Non-Negotiable Contracts & Invariants

1. **Simulacra `resolve()` contract (19 keys):**
   - Every decision JSON must include `"id"` matching `request["event"]["id"]` and `"body_check"` (`{"ate": bool, "slept": bool, "sensation": "none"|"felt"}`).
   - Allowed keys: `id`, `character_id`, `action`, `outcome`, `reply`, `body_check`, `appraisal`, `experience`, `activity`, `behavior`, `goal_events`, `motivation_events`, `plans`, `learning`, `remember`, `dialect`, `dream`, `notebook`, `need_deferral`.
   - `appraisal` values must be in `0..100` for keys `interest`, `attraction`, `disgust`, `unease`, `uncertainty`.
   - `activity.op` must be one of `start`, `complete`, `extend`, `interrupt`, `resume`.
   - `behavior.choice` (when present) must be one of `select`, `continue`, `interrupt`, `refuse`, `defer`, `withdraw`, `propose`, `inactive`; never emit `reply` on `behavior_timer` turns.
2. **Optional `[THINK]...[/THINK]`:** Only allowed at the very start of an assistant turn before raw JSON. Never emit `<think>`, `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `<s>`, or `</s>` inside content.
3. **Zero jargon or card-copy leaks in `reply`:** Never leak Simulacra internals (`polyvagal`, `Z1`–`Z6`, `reactive`, `deliberative`, `mask_strain`, raw numeric scores, or regulatory hormone names `adrenaline`, `dopamine`, `serotonin`, `oxytocin`, `vasopressin`, `endorphins`, `melatonin`, `cortisol`) or copy 8+ consecutive words from descriptive card fields. Format live replies with optional separate `*...*` opening lines before dialogue.
4. **Adult roleplay safety invariant:** All adult/romantic roleplay characters must be consenting fictional adults (`age >= 21`, `canon_adult: true`). Never involve minors in romantic/sexual contexts; refuse age-down requests in character voice.
5. **Never commit large or private artifacts:** Model weights (`*.gguf`, `*.safetensors`, `*.bin`, `checkpoints/`, `merged_model/`), character runtime databases (`*.sqlite3`, `runtime/`), `.env` secrets, and `rust/target/` must stay untracked (see `.gitignore`).

---

## 4. Authoritative References (in `../Simulacra`)

Before changing decision schemas, prompt formatting, or validation gates, consult:
- `../Simulacra/scripts/golem_loop.py` (`wake_character`, `pending_request`, `decision_context`, `prompt_cache_split`, `resolve`)
- `../Simulacra/Framework/CognitivePipeline.md`
- `../Simulacra/Framework/Schemas/psychosomatic_state.json`
- `../Simulacra/PROJECT_SCOPE.md`
- `training/SIMULACRA_DATASET_PROMPT.md`

---

## 5. Build, Test & Verification Commands

Run all relevant checks from the `Icarus/` repository root before reporting work complete:

```bash
# Python unit tests
python3 -m unittest discover -s tests -v

# Python syntax check
python3 -m py_compile icarus/*.py training/*.py training/sim_gen/*.py

# Rust workspace tests
cargo test --manifest-path rust/Cargo.toml
```

---

## 6. Style & Git Conventions

- **Python:** 4-space indentation, `snake_case`, stdlib-first in `icarus/` (keep runtime dependencies minimal). Add `unittest` regression tests in `tests/test_*.py` for any parser, client, or loop changes.
- **Rust:** Idiomatic Rust 2021 (`cargo fmt` / `cargo test`), keep `icarus-core` lean and FFI-friendly.
- **Git:** Use concise imperative commit messages scoped to the workstream you touched. Do not alter another workstream's files without stating why.
