# Icarus

Lean multimodal SLM training, validation, and GGUF export pipeline targeting unified [Simulacra](../Simulacra) (Python + `rust/`).

## Boundary

- **Simulacra** (`../Simulacra`, override via `SIMULACRA_PATH`) is external, model-agnostic, and authoritative for `resolve()`, `turn_schema()`, and `render_presentation()`.
- **Icarus** trains a fast **≤ 2-epoch** LoRA on **`mistralai/Ministral-3-3B-Base-2512`** (vision tower & projector frozen) and exports a standard `Q4_K_M` `.gguf` + `mmproj` pair usable by any `llama.cpp` / OpenAI-compatible host.
- **Tier 1 purity:** Shared base weights use only synthetic adult characters (`age >= 21`, `canon_adult: true`). Never mix canonical cast logs or memories into Tier 1.

## Layout

- `training/chat_template.jinja` — Canonical Mistral 3 chat template (`<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][INST]...[/INST]...</s>`).
- `training/contract.py` — Dynamic contract loader and validator backed directly by `../Simulacra`.
- `training/validate_dataset.py` — Validates JSONL training/eval sets against `Simulacra`'s current `turn_schema`, `body_check`, `presentation`, and `appraisal` rules.
- `training/train_lora.py` — `bfloat16` LoRA SFT (language layers only, vision frozen, assistant-only loss masking, ≤ 2 epochs).
- `training/merge_and_export.py` — Merges best LoRA adapter and exports `Q4_K_M` GGUF + `mmproj` via `llama.cpp`.
- `eval/` — Held-out evaluation against live `Simulacra` + `llama-server`.
- `tests/` — Unit tests.

## Quick Verification

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m py_compile training/*.py
```
