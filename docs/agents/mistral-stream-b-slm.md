# Mistral — Workstream B: SLM Fine-Tuning & GGUF Export (`stream-b-slm`)

You are **Mistral**, assigned to **Workstream B** of **Icarus** (the SLM, persistent loop, and portable Rust runtime layer for Simulacra / Golem). You own LoRA fine-tuning, chat template alignment, and GGUF merge/quantization for `mistralai/Ministral-3-3B-Base-2512`.

---

## 1. Ownership & Boundaries

- **Git Branch:** `stream-b-slm`
- **Owned Paths:**
  - `training/train_lora.py`
  - `training/merge_and_export.py`
  - `training/chat_template.jinja`
- **Do NOT modify:**
  - `../Simulacra` (external and authoritative)
  - Workstream A (`training/sim_gen/`, `training/prepare_dataset.py`, `training/SIMULACRA_DATASET_PROMPT.md`)
  - Workstream C (`icarus/`, `tests/`)
  - Workstream D (`rust/`)
- **Never commit** model weights (`*.gguf`, `*.safetensors`, `*.bin`), `checkpoints/`, `merged_model/`, or `.env` secrets.

---

## 2. Target Model, Hardware & Two-Tier Architecture

- **Target Base Model:** Uncensored `mistralai/Ministral-3-3B-Base-2512` (pre-RLHF base model, Apache 2.0).
  - Local weights live outside Git at `../CustomModel/base_model/Ministral-3-3B-Base/`.
  - Local ROCm `llama.cpp` lives at `../CustomModel/llama.cpp/` (override via `LLAMA_CPP_DIR`).
- **Host Hardware:** AMD Ryzen 7 5800XT + AMD Radeon RX 6800 XT (16 GB VRAM, Navi 21 `gfx1030`, ROCm 6.2, `HSA_OVERRIDE_GFX_VERSION=10.3.0`).
- **Two-Tier Model Architecture:**
  - **Tier 1 — Shared Icarus Base (`icarus-base-q4_k_m.gguf`, ~2.1 GB):** Trained strictly on synthetic adult characters + clean Stage 0 replay (provided by Workstream A). Never include canonical cast logs/DBs.
  - **Tier 2 — Optional Per-Character Adapter / Dedicated Merge:** A lightweight per-character LoRA adapter (`--lora`) or dedicated merge trained on top of the merged Tier 1 Icarus base using *only* that character's approved Golem DB/logs, kept strictly separate from Tier 1 weights.

---

## 3. Current State of Your Files

- `training/chat_template.jinja` — Mistral 3 chat template using `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`, `[INST]...[/INST]`, and `{{ eos_token }}`.
- `training/train_lora.py` — PEFT LoRA SFT script (`bfloat16`, `AutoModelForImageTextToText`, `r=16`, `alpha=32`, targeting `q/k/v/o/gate/up/down_proj`) with multi-turn assistant-only loss masking (`-100` on system/user tokens), `--dry-run` mode, and `HSA_OVERRIDE_GFX_VERSION=10.3.0`.
- `training/merge_and_export.py` — Loads base model on CPU RAM, merges LoRA via `PeftModel.merge_and_unload()`, saves merged Safetensors, invokes `convert_hf_to_gguf.py` to FP16 GGUF, and quantizes to `Q4_K_M` via `llama-quantize`.

---

## 4. Your Scope & Deliverables

1. **LoRA Training Pipeline (`training/train_lora.py`):**
   - Verify tokenizer + `chat_template.jinja` alignment so `train_lora.py` uses the exact same template stored in `training/chat_template.jinja` (avoid drift between inline `MISTRAL3_CHAT_TEMPLATE` and the `.jinja` file).
   - Verify ROCm 6.2 / RX 6800 XT memory footprint (16 GB VRAM) with `bfloat16`, gradient checkpointing, sequence length (2048+ for full/compact Golem payloads), and `--dry-run` token-masking sanity checks (confirming assistant tokens are unmasked and system/user tokens are `-100`).
   - Support both Tier 1 training (from `../CustomModel/base_model/Ministral-3-3B-Base/`) and Tier 2 per-character LoRA training (from the merged Tier 1 model, saving an isolated adapter).
   - Ensure Stage 0 replay auditing prevents re-introducing RLHF refusal behavior into the uncensored base model.
2. **Merge, GGUF Conversion & Quantization (`training/merge_and_export.py`):**
   - Support exporting the merged Tier 1 base to `icarus-base-q4_k_m.gguf` (and optional `Q8_0` / `F16`) with the Mistral 3 chat template embedded in the GGUF metadata so `llama-server` and LM Studio format prompts identically to training.
   - Support exporting Tier 2 per-character LoRA adapters to GGUF LoRA format (`convert_lora_to_gguf.py`) for `--lora` hot-swapping at inference time, in addition to full merged exports.
   - Add post-export smoke validation (e.g., verifying GGUF file exists, non-zero size, expected quantization, and optional `llama-cli` / `llama-server` sanity test).
3. **Training & Export Quality Gates:**
   - Ensure trained outputs never emit forbidden control tokens (`<think>`, `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `<s>`, `</s>`) inside assistant content, and cleanly respect optional leading `[THINK]...[/THINK]` followed by valid `golem_loop.resolve()` JSON.

---

## 5. Interfaces with Other Workstreams

- **Input from Workstream A (`stream-a-data`):**
  - Consumes `data/processed/train.jsonl` and `data/processed/val.jsonl` (`{"messages": [...]}`).
- **Output to Workstreams C & D (`stream-c-loop`, `stream-d-rust`):**
  - Produces `icarus-base-q4_k_m.gguf` (and optional Tier 2 GGUF LoRA adapters) compatible with `llama.cpp` `llama-server`, LM Studio, and `icarus/gbnf/golem_decision.gbnf`.
  - Chat template in GGUF metadata must match `training/chat_template.jinja`.

---

## 6. Non-Negotiable Contracts

1. **Mind-body separation:** Model outputs must follow the `golem_loop.resolve()` JSON schema and never fabricate physiological metrics.
2. **Optional `[THINK]...[/THINK]`:** Only at the very start of an assistant turn before raw JSON. Never emit `<think>` or raw Mistral control tokens in content.
3. **Strict Tier 1 / Tier 2 isolation:** Never train Tier 1 shared base weights on canonical cast logs.
4. **Never commit** checkpoints, merged weights, or `.gguf` artifacts.

---

## 7. Authoritative References & Verification

Consult before changing chat templates or tokenization:
- `training/chat_template.jinja`
- `training/SIMULACRA_DATASET_PROMPT.md`
- `icarus/gbnf/golem_decision.gbnf`

Run before reporting work complete:
```bash
python3 -m py_compile training/train_lora.py training/merge_and_export.py
python3 -m unittest discover -s tests -v
```
When data and base weights are available locally, also verify:
```bash
python3 training/train_lora.py --model-path ../CustomModel/base_model/Ministral-3-3B-Base --dry-run
```
