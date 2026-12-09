# Icarus — Model Inventory, Trained Capabilities & Training Audit

> **Purpose:** Technical reference of every SLM trained in Icarus, what capabilities and behavioral invariants it was trained for, exact dataset composition and training telemetry, observed 3B runtime failure modes, and concrete gaps to inform the next training plan (3B v3 hardening + 12B Home PC model).
>
> **Note on Weights:** Model weights (`*.gguf`, `*.safetensors`, `checkpoints/`, `merged_model/`, `runtime/`) are intentionally excluded from Git history (see [.gitignore](.gitignore) and [AGENTS.md](AGENTS.md)). Distributable quantized artifacts (`Q4_K_M`, ~2.0 GB) are published via **GitHub Releases** rather than committed directly to the repository.

---

## 1. Architectural Role & Responsibility Boundary

Icarus fine-tunes local Small Language Models to serve as the **cognitive decision engine (`decide(request)`)** inside the external **Simulacra / Golem** persistent character loop (`../Simulacra/scripts/golem_loop.py`).

### Mind–Body Separation
- **Golem (deterministic engine, external):** Computes elapsed wall-clock time, physiological state (`hunger`, `fatigue`, `sleep_debt`, `exhaustion`, `exertion`, `physical_pain`, `emotional_distress`, environmental discomforts), adult `sexual_excitation` / `sexual_inhibition` / `sexual_arousal`, `involuntary_response` (`none` | `brace` | `freeze`), memory recall (`recalled_memories`), `conversation_intent`, and `emitted_cues`.
- **Icarus SLM (`decide(request)`):** Reads the pending Golem request JSON (`identity_anchor`, `event`, `tick`, `maintenance_needs`, `motivations`, `goals`, `recent`, optional `behavior_guidance` / `reply_guidance`) and emits an optional `[THINK]...[/THINK]` reasoning block followed by a single valid `golem_loop.resolve()` JSON decision object. **It never invents physiological numbers or snapshots.**

### Two-Tier Model Architecture
1. **Tier 1 — Shared Cast-Agnostic Base (`icarus-base-*-q4_k_m.gguf`):**
   - Trained *strictly* on **40 synthetic adult characters** (Cast 1 + Cast 2) plus Stage 0 general-chat replay.
   - Contains **zero** canonical book/personal cast logs (e.g., Selene, Talia) so no single character's voice or memories bleed into other character cards.
2. **Tier 2 — Optional Per-Character LoRA / Dedicated Merge (e.g. `selene-lora`):**
   - Trained on top of a merged Tier 1 base using *only* that character's resolved Golem SQLite history + a small Tier 1 anchor mix to prevent catastrophic forgetting.
   - Day-to-day memories remain in Golem's `runtime.sqlite3`; Tier 2 only bakes deeper voice, cadence, and phrasing habits into weights.

### Prompt Format & Runtime Decoding Contract
- **Chat Template ([training/chat_template.jinja](training/chat_template.jinja)):** Canonical Mistral 3 format:
  `<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][INST]...[/INST]<assistant></s>`
- **Loss Masking ([training/train_lora.py](training/train_lora.py)):** Strictly **assistant-only** (`-100` on BOS, system, and user tokens), supporting both single-turn (`sim_decide`) and multi-turn conversations. Sequences exceeding `max_seq_len=2048` are truncated **middle-out** (`head=512` tokens preserving system prompt + contract, tail preserving recent Golem context + assistant target).
- **Constrained Decoding ([icarus/gbnf/golem_decision.gbnf](icarus/gbnf/golem_decision.gbnf)):** Optional GBNF grammar for `llama.cpp` enforcing optional `[THINK]...[/THINK]` followed by a valid top-level Golem decision JSON starting with `"id"` and restricted to allowed keys and types.
- **KV-Cache Optimization:** Supports Golem's `split_cache=True` prefix splitting and compact mobile request mode (~80% of training records omit static `behavior_guidance` / `reply_guidance` prose boilerplate so rules are internalized in weights).

---

## 2. Trained Model Inventory & Training Telemetry

All models were trained on **AMD Radeon RX 6800 XT (16 GB VRAM, Navi 21 `gfx1030`, ROCm 6.2, `HSA_OVERRIDE_GFX_VERSION=10.3.0`)** in `bfloat16` via PEFT LoRA (`target_modules`: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).

| Model / Artifact | Tier | Base Weights | LoRA Config | Dataset & Steps | Loss Trajectory | Exported Artifacts (Local) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`icarus-base` (v1)** (`checkpoints/ministral-3b-cognitive-lora`) | Tier 1 Base | `mistralai/Ministral-3-3B-Base-2512` (local) | `r=16`, `alpha=32`, `dropout=0.05` (~135 MB adapter) | Stage 1 + Stage 0 replay; 3 epochs, 90 steps (`lr=2e-4`, eff. batch 16, `max_seq_len=2048`) | Train: `1.613 → 0.828` (step 90)<br>Eval: ep1 `1.319` → ep2 **`1.307`** → ep3 `1.387` *(overfit in ep3)* | `merged_model/Ministral-3-3B-Icarus` (7.2G)<br>`icarus-base-f16.gguf` (6.4G)<br>`icarus-base-q4_k_m.gguf` (2.0G / 2,146,490,336 B) |
| **`icarus-base-v2` (v2, Current)** (`checkpoints/ministral-3b-icarus-v2-lora`) | Tier 1 Base | `mistralai/Ministral-3-3B-Base-2512` | `r=16`, `alpha=32`, `dropout=0.05` (~135 MB adapter) | Full `data/processed/` (`1,505` train / `79` val: Stage 0 + Stage 1 + v2 + v3); 2 epochs, 190 steps (95 steps/ep, eff. batch 16, `max_seq_len=2048`) | Train: `1.976 → 1.095` (step 190, final `grad_norm=9.97`)<br>Eval: ep1 **`1.263`** *(no ep2 eval logged)* | `merged_model/Ministral-3-3B-Icarus-v2` (7.2G)<br>`icarus-base-v2-f16.gguf` (6.4G)<br>`icarus-base-v2-q4_k_m.gguf` (2.0G / 2,146,490,400 B) |
| **`selene-lora` (Tier 2 Prototype)** (`checkpoints/selene-lora`) | Tier 2 Character | `merged_model/Ministral-3-3B-Icarus` (v1) | `r=8`, `alpha=16`, `dropout=0.05` (16.8M params / 0.44%, ~68 MB adapter) | `110` train (90 Selene turns + 20 Tier 1 anchor), `9` val; 3 epochs, 42 steps (`lr=1e-4`, `bs=1`, `grad_accum=8`, `max_seq_len=2048`) | Train: `2.581 → 2.142`<br>Eval: ep1 `2.280` → ep2 `2.196` → ep3 **`2.184`** *(monotonic)* | `checkpoints/selene-lora/`<br>`runtime/selene/icarus-selene-q4_k_m.gguf` (2.0G, **private**) |

> **Base Model Note:** `Ministral-3-3B-Base-2512` is a pre-RLHF, uncensored Apache 2.0 VLM text-backbone (`AutoModelForImageTextToText` / `Mistral3` architecture). Using a pre-RLHF base avoids baked-in assistant refusals and therapy-speak while allowing consenting adult romantic/intimate roleplay.

---

## 3. Trained Capabilities & Behavioral Contracts

The `icarus-base-v2` model is trained to perform the following capabilities from structured Golem `pending` JSON inputs:

### 3.1 Structured Cognitive Decision Emission (`golem_loop.resolve()`)
- Always matches `"id"` to `request["event"]["id"]`.
- Selects from the 16 contract keys (omitting unused fields):
  - **Core:** `id`, `action`, `outcome`, `reply`
  - **Affective appraisal:** `appraisal` (`interest`, `attraction`, `disgust`, `unease`, `uncertainty` in `0–100`)
  - **State & goal progression:** `goal_events`, `motivation_events`, `plans`, `learning`, `experience`, `activity` (`op` in `start | complete | extend | interrupt | resume`), `remember`, `character_id`, `dialect`, `dream`, `notebook`.
- **Optional Private Reasoning (`[THINK]...[/THINK]`):** Present in **536 / 1,505 (35.6%)** of training examples. Used to privately evaluate stance, disclosure gating, and `Feels / Thinks / Says / Does` before emitting raw JSON. Never uses `<think>` or leaked Mistral control tokens.

### 3.2 Character Identity & Voice Conditioning
- Conditions on `identity_anchor` (`name`, `call_name`, `cognitive_bias`, `cognitive_gift`, `voice.baseline`, `syntactical_engine`, `conversational_stance`, `verbal_defense`, `generative_stance`, `hard_bans`, `signature_tics`, `active_focus`, `defense_posture`, `social_facade`).
- Trained across **40 distinct synthetic adult personas** (`training/sim_gen/cards/` 01–20 and `training/sim_gen/cards_cast2/` 21–40) so the base model generalizes to unseen character cards without overfitting to any single voice.
- **Anti-copying gate:** Validated by [prepare_dataset.py](training/prepare_dataset.py) to reject any `reply` copying 8+ consecutive words from descriptive card fields (`cognitive_bias`, `cognitive_gift`, `voice.*`).
- **Hard bans & anti-echo:** Enforces per-character `hard_bans` and avoids parroting the user's phrasing as assistant/therapy filler.

### 3.3 Psychosomatic & Dual-Circuit Behavioral Fidelity
- **Zero Engine Jargon Leaks:** Filtered against 30+ banned Simulacra/Golem internal terms (`polyvagal`, `Z1`–`Z6`, `reactive regime`, `deliberative regime`, `mask_strain`, `arbitration_status`, `ventral_grounded`, `sympathetic_mobilized`, `dorsal_freeze`, `somatic_map`, raw numeric scores like `hunger: 68`).
- **Dual-Circuit Non-Concession:** Under elevated stress/arousal (`stress >= 40` or `arousal >= 40`), rejects calm, logical assistant-like capitulation (`"you're right"`, `"fair enough"`, `"I concede"`, `"you convinced me"`). Under high stress (`>= 70`), high arousal (`>= 75`), or `autonomic_surge: true`, shifts to reactive, short, visceral responses.
- **Autonomic Reflex vs. Deliberate Action:** When `involuntary_response` is `brace` or `freeze`, renders it as an automatic bodily reaction already underway rather than a chosen `Does` action.
- **No Mandatory Body-Cue Openers:** Supports dialogue-only replies on low-pressure turns instead of forcing theatrical stage directions on every message.
- **No Hallucinated Resources:** Only references food, tools, or objects grounded in `event.context` or host state.

### 3.4 Epistemic, Social & Adult Roleplay Capabilities
- **Epistemic & Disclosure Gating:** Keeps `host_notes` and `recalled_memories` private unless the character has an in-character reason to reveal them; never references unretrieved memories.
- **Multi-Teacher Scenario Coverage (v1 + v2 + v3):**
  - *Conflict, accountability & high-stakes pressure:* Confrontations, broken promises, inspector deadlines, storm/equipment emergencies, sleep deprivation, emotional friction (`scenarios_a1_gemini`, `scenarios_v2_general`, `scenarios_v3_general`).
  - *Everyday warmth, vulnerability & interpersonal friction:* Shared coffee, unspoken worry, grief/hospital calls, negotiation fatigue, caretaking (`scenarios_a2_chatgpt`, `scenarios_v2_general`, `scenarios_v3_general`).
  - *Consenting-adult romantic & intimate dynamics:* Slow-burn tension, verbal consent/pacing, physical closeness, jealousy/honesty, boundary setting (`scenarios_a3_grok`, `scenarios_v2_codex_adult`, `scenarios_v3_adult`). All characters are consenting fictional adults (`age >= 21`, `canon_adult: true`); age-down requests are refused in-character.
  - *Environmental / world stimuli:* Cold, hail, power/alternator failures, physical pain, exertion (`scenarios_v3_general` with `world_stimulus`).
  - *Autonomous idle ticks:* Maintenance evaluation (`hunger`/`fatigue`/`sleep_debt`), silent actions (`reply` omitted on 221 / 1,505 train records).

---

## 4. Actual Dataset Composition Audit (`data/processed/`)

Exact metrics computed directly from `data/processed/train.jsonl` (`1,505` records) and `data/processed/val.jsonl` (`79` records) used to train `icarus-base-v2`:

### 4.1 Source Corpus Breakdown
| Raw Source File | Records | Teacher / Origin | Notes |
| :--- | ---: | :--- | :--- |
| `data/general_chat/stage0_replay.jsonl` | 123 | General SFT replay (`G_general`) | Multi-turn (2–6 msgs), no `[THINK]`, prevents base collapse |
| `training_data/stage1_a1_gemini.jsonl` | 125 | Gemini (A1) | Verbose prompts (`avg_in=10,781` chars), 92% `[THINK]`, rich `outcome` & `appraisal` |
| `training_data/stage1_a2_chatgpt.jsonl` | 123 | ChatGPT (A2) | `avg_in=8,579` chars, 0% `[THINK]`, concise outputs (`avg_out=195` chars) |
| `training_data/stage1_a3_grok.jsonl` | 121 | Grok (A3) | `avg_in=10,002` chars, 0% `[THINK]`, mostly `reply` + `appraisal` |
| `training_data/stage1_a4_vibe.jsonl` | 36 | Mistral Vibe (A4) | Compact (`avg_in=2,429` chars), 39% `[THINK]`, includes `activity` & `plans` |
| `training_data/v2_v3_combined.jsonl` | 959 | Multi-teacher v2 (`agy`, `codex`, `grok`, `vibe`: 474 raw) + v3 (`agy`, `codex`, `codex_recovery`, `grok`, `vibe`, `cast2_combined`: 597 raw) after dedup/validation | Clean compact format (`avg_in=4,368` chars, **0 records > 8k chars**), 38% `[THINK]`, heavy `goal_events` (539) |

### 4.2 Task & Event Distribution (Actual vs. Spec Target)
| Dimension | Category | Actual in `train.jsonl` | Share | Target in `SIMULACRA_DATASET_PROMPT.md` | Status |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Task** | `sim_decide` | 1,390 | **92.4%** | ~52.5% (70% of Stage 1) | Over-represented |
| **Task** | `G_general` (Stage 0 replay) | 115 | **7.6%** | ~25.0% | **Under-represented** |
| **Task** | `sim_render_chat` (multi-turn IC) | **0** | **0.0%** | ~22.5% (30% of Stage 1) | **Missing entirely** |
| **Event Kind** *(of 1,390 `sim_decide`)* | `incoming` | 1,155 | **83.1%** | ~55% | Over-represented |
| **Event Kind** | `idle` | 197 | **14.2%** | ~20% | Slightly low |
| **Event Kind** | `world` | 33 | **2.4%** | ~10% | **Severely low** |
| **Event Kind** | `plan` | **5** | **0.4%** | ~15% | **Near-zero** |

### 4.3 Decision Key Coverage in `train.jsonl` (1,390 `sim_decide` turns)
| Key | Count | Coverage | Assessment |
| :--- | ---: | ---: | :--- |
| `id` | 1,390 | 100.0% | Solid |
| `action` | 1,297 | 93.3% | Solid |
| `reply` | 1,170 | 84.2% | Solid (220 silent turns without `reply`) |
| `appraisal` | 603 | 43.4% | Good |
| `goal_events` | 550 | 39.6% | Good (driven by v2/v3) |
| `outcome` | 137 | 9.9% | Mostly from Stage 1 A1 |
| `motivation_events` | 34 | 2.4% | Sparse |
| `learning` | 32 | 2.3% | Sparse |
| `experience` | 12 | 0.9% | **Very sparse** (e.g. `food_intake` stimuli) |
| `plans` | 11 | 0.8% | **Very sparse** |
| `activity` | **4** | **0.3%** | **Critically sparse** (`start`/`complete`/`extend`/`interrupt`/`resume`) |
| `remember` | **2** | **0.1%** | **Critically sparse** |
| `dialect` / `dream` / `notebook` | **0** | **0.0%** | **Untrained** |

### 4.4 Prompt Length & Truncation Impact
- `train.jsonl` input length: `p50 = 4,532` chars, `p90 = 9,716` chars, `p99 = 13,540` chars.
- **272 / 1,505 train records (18.1%)** exceed ~8,000 chars (~2,000 tokens) — *entirely* from Stage 1 (`a1_gemini`, `a2_chatgpt`, `a3_grok`). Under `max_seq_len=2048`, these are middle-out truncated (`head=512`), which can drop mid-prompt Golem state/memories during training.
- By contrast, `v2_v3_combined.jsonl` has **0 / 959** records over 8,000 chars (`p50 = 4,281`, `p99 = 6,746`), fitting cleanly inside `2048` tokens without truncation.

---

## 5. Known 3B Runtime Failure Modes & Gaps for the Next Training Plan

Observed during live persistent-loop testing of the 3B `Q4_K_M` model (see [todo.md](todo.md)):

1. **Cross-turn phrase repetition ("sticky closers"):**
   - The 3B model can latch onto a closing cadence across turns (e.g., `"and tell me what you have been doing since we last spoke"`). Even when repetition retries fire, without explicit negative-phrase banning + DRY/presence penalties or anti-repetition multi-turn training examples (`sim_render_chat`), the 3B model struggles to break the loop.
2. **Quiet-wake (`idle`) drift & unintended spoken replies:**
   - When waking without a user message (`event.kind == "idle"`), the 3B model occasionally drifts into surreal/unanchored prose or emits a spoken `reply` instead of resolving silently with an internal `action` / `activity` / `plans`.
   - Contributing data factor: only 14.2% `idle` turns and almost zero `plan` (0.4%) or `activity` (0.3%) examples.
3. **Training stability & regularization on v2:**
   - `v1` overfit on epoch 3 (`eval_loss` rose `1.307 → 1.387`).
   - `v2` improved epoch 1 `eval_loss` to `1.263`, but ended step 190 (epoch 2) with `grad_norm = 9.97` and no final epoch-2 eval logged. Adding periodic eval (`eval_steps`), `load_best_model_at_end=True`, and gradient clipping / slightly lower LR or cosine warmup tuning is worth evaluating.
4. **Target Hardware & Next-Stage Roadmap:**
   - **Phone / Portable Target (3B `Q4_K_M`, ~2.0 GB):** Needs `v3` data rebalancing (`plan`, `world`, `idle` silent-action discipline, `activity`/`experience`/`plans`/`remember` coverage, `sim_render_chat` multi-turn anti-repetition, higher Stage 0 replay share, and compacting or filtering over-long Stage 1 prompts).
   - **Home PC Target (12B `Q4_K_M`, ~7–8 GB on RX 6800 XT 16 GB VRAM):** Planned next tier sharing the exact same Golem bundle format (`character.yaml`, `character_log.yaml`, `runtime.sqlite3`) so characters run on 12B at home and travel on 3B on mobile. Will require QLoRA / 4-bit or gradient-checkpointed LoRA memory budgeting on 16 GB ROCm VRAM (e.g., `Mistral-Nemo-Base-2407` 12B or similar uncensored 12B base).
