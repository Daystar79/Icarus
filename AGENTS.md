# Icarus — Agent Guidelines

**Icarus** is the lean multimodal SLM training, validation, and GGUF export pipeline targeting the unified **Simulacra** runtime (`../Simulacra`, including `../Simulacra/rust/`).

## 1. Architectural Boundaries

- **Simulacra is external, model-agnostic, and authoritative.** It lives at `../Simulacra` (override via `SIMULACRA_PATH`). **Do not modify `../Simulacra`** unless explicitly instructed, and **do not add Icarus-specific coupling** inside `Simulacra`.
- **Target SLM:** `mistralai/Ministral-3-3B-Base-2512` (multimodal vision + text, pre-RLHF base, Apache 2.0). Local base weights live outside Git at `../CustomModel/base_model/Ministral-3-3B-Base/`.
- **Frozen vision tower:** During decision-contract LoRA SFT, freeze the vision encoder and multimodal projector so training stays fast (≤ 2 epochs on RX 6800 XT) and vision stays intact for `mmproj` export.
- **Tier 1 purity:** Shared base weights (`icarus-base-q4_k_m.gguf`) must use *only* consenting synthetic adult characters (`age >= 21`, `canon_adult: true`). Never include canonical cast logs or memories (e.g., Talia, Selene, or book characters) in Tier 1 training data.
- **Host hardware:** AMD Ryzen 7 5800XT + AMD Radeon RX 6800 XT (16 GB VRAM, `gfx1030`, ROCm, `HSA_OVERRIDE_GFX_VERSION=10.3.0`), system `llama.cpp` (`/usr/bin/llama-server`, `llama-quantize`).

## 2. Non-Negotiable Simulacra Contracts

Always derive schema rules dynamically via `training/contract.py` (which imports `../Simulacra/scripts/golem_loop_modules/lifecycle.py` and `decision_packet.py`):

1. **`id`** must match `request["event"]["id"]`.
2. **`body_check`** is required with all **4** fields: `{"ate": bool, "slept": bool, "sensation": "none"|"felt", "peaked": bool}`.
   - `sensation: "felt"` requires a bodily field in `experience.stimulus`.
   - `ate: false` must not conflict with `experience.stimulus.food_intake`.
3. **`presentation`** uses split fields `does`, `emotion`, `tell`, `says` — never legacy `feels`. Never emit `presentation.says` or `reply` on `behavior_timer` turns.
4. **`appraisal`** values must be numbers in `0..100` for `interest`, `attraction`, `disgust`, `unease`, `uncertainty`.
5. **`activity.op`** in `start|complete|extend|interrupt|resume`; **`activity.state`** in `awake|resting|sleeping`; never set `food_intake` on `activity.op="start"`.
6. **Optional `[THINK]...[/THINK]`:** Only at the very start of an assistant turn before raw JSON. Never emit `<think>`, `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `<s>`, or `</s>` inside content.
7. **Zero private artifacts in Git:** Never commit `*.gguf`, `*.safetensors`, `*.bin`, `*.pt`, `checkpoints/`, `merged_model/`, `runtime/`, `.venv/`, or `*.sqlite3`.

## 3. Verification Commands

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m py_compile training/*.py
.venv/bin/python training/validate_dataset.py data/processed/train.jsonl
```
