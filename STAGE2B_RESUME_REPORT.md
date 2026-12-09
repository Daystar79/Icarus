# Icarus — Stage 2B Dyadic Bridge Report & Resume Plan

**Date:** 2026-12-06  
**Target Model Evaluated:** `icarus-base-stage2.1-q4_k_m.gguf` (`merged_model/Ministral-3-3B-Icarus-stage2.1`, 2.0 GB Q4_K_M)  
**Hardware:** AMD Radeon RX 6800 XT (16 GB VRAM, `gfx1030`, ROCm 6.2)

---

## 1. Completed Today (Ready to Build On)

1. **Stage 2 & Stage 2.1 Models Trained, Merged & Verified:**
   - **Stage 2:** Finished Epoch 2 (`eval_loss = 1.078`, `train_loss = 0.7165`) → `icarus-base-stage2-q4_k_m.gguf` (`2,047.1 MB`, verified GGUF + embedded `chat_template.jinja`).
   - **Stage 2.1 (`body_check` micro-adaptation):** Generated `246` `golem_loop.resolve()`-verified turns (`agy-cli` + 2× `codex-cli`), built `data/stage2_1/` (`497` train / `129` val, `0` overlap with 8 held-out characters), trained 2-epoch LoRA (`r=8, alpha=16, lr=5e-5`, held-out `eval_loss = 0.985 → 0.9866`), merged & exported `icarus-base-stage2.1-q4_k_m.gguf` (`2,047.1 MB`, verified).
2. **Ground-Up Rebuild of Python Host (`icarus/`) & Rust Mobile Layer (`rust/`):**
   - **Python (`63/63` unit tests passing, `py_compile` clean):**
     - New single contract source of truth `icarus/contract.py` (18 `ALLOWED_DECISION_KEYS`, 16 `BODY_STIMULUS_FIELDS`, 75 `REGION_ZONE` + `skin`/`whole_body`) with `render_golem_decision_gbnf()` generating `icarus/gbnf/golem_decision.gbnf` directly so Python and GBNF cannot drift.
     - Rebuilt `icarus/decision.py` & `icarus/loop_host.py`: full `body_check` + cross-checks, `somatic_map` (`0..100` int intensities), `need_deferral`, `null` optional-field stripping, `compact_request()` preserving `body_echo`/`pressing_needs`/`goal_guidance`/`expression_guidance`, pre-flight `validate_init_files()` on `init`, clean `format_chat_reply()` somatic/paragraph formatting, and opt-in `--check-repetition` (off by default).
     - Added `TestContractParityWithSimulacra` asserting 100% parity with `../Simulacra`.
   - **Rust (`17/17` tests passing, `cargo fmt --check` clean, 0 warnings):**
     - New `rust/crates/icarus-core/src/somatic.rs` + rebuilt `decision.rs`, `bundle.rs` (card↔log `character_id` consistency + SQLite3/GGUF magic checks), `lib.rs` (FFI JSON helpers), and `icarus-cli/src/main.rs`.
3. **800-Turn Stage 2B Held-Out Dyadic Bridge Evaluation:**
   - Script: `training/eval_bridge.py`
   - Artifacts: `runtime/eval_stage2_1_bridge/summary.json` and `runtime/eval_stage2_1_bridge/trace.jsonl`
   - Scope: 8 unseen held-out synthetic adult characters × 100 live Golem turns each (`split_cache=True`, `--use-grammar`, `21m 57s`).

---

## 2. Stage 2B Eval Results (`icarus-base-stage2.1-q4_k_m.gguf`)

*(Excluding `24` harness `plan` turns missing `at` timestamp and `59` cascading `NO_DECISION` rows → `717` live model turns.)*

| Metric | Result | Assessment |
| :--- | ---: | :--- |
| **Incoming resolution rate** | `453 / 537` (**84.4%**) | Good, but `first_pass` is only **37.5%** |
| **Idle resolution rate** | `63 / 67` (**94.0%**) | Strong (`64.0%` silent non-incoming discipline) |
| **World resolution rate** | `76 / 113` (**67.3%**) | Weakest — body/food cross-check friction |
| **Assistant-speak collapse** | `8 / 592` (**1.3%**) | Very strong character voice across 8 unseen cards |
| **Opener / Action diversity** | **76.1%** / **79.9%** | Healthy variety across 800 turns |
| **Prose-vs-paperwork misses** | `ate=0`, `slept=0`, `sens=3` | Almost zero prose contradictions |
| **Active `body_check` writebacks** | `ate=31`, `ate+felt=1`, `slept=2`, `felt=8` | Firing, though `92.9%` (`550/592`) is `all_quiet` |
| **Real `appraisal` (emotional writeback)** | `35 / 592` (**5.9%**) | **Major gap:** `418` (`70.6%`) emitted empty `appraisal: {}` |
| **`[THINK]` reasoning rate** | `0 / 592` (**0.0%**) | **Major gap:** Skipped `[THINK]` under GBNF |

### Top Model Failure Modes
1. **`50` failures:** `body_check.sensation = "felt"` without a bodily field in `experience.stimulus`
2. **`16` failures:** `food_intake` set on `activity.op == "start"`
3. **`12` failures:** Missing `body_check`
4. **`9` failures:** `body_check.ate = false` while `food_intake` was recorded
5. **`6` failures:** Invalid `activity.state` (not `awake | resting | sleeping`)

---

## 3. Exact Resume Steps (Next Session)

**Core Philosophy (Locked In):** Icarus's one job is to complete the **Simulacra ↔ Golem dyadic state machine**. Use **behavioral modeling** (not DPO mode-collapse): Icarus drives choices itself (including valid mind-over-body overrides), graded into `consistent`, `justified_divergence` (grounded in `[THINK]`), or `unjustified_drift`.

### Step A — 5-Minute Host & Eval Tightening (Before Training)
1. In `icarus/contract.py` → regenerate `icarus/gbnf/golem_decision.gbnf`:
   - Disallow empty `appraisal: {}` (require ≥1 appraisal key when `appraisal` is present).
   - Lock `activity.state` to `"awake" | "resting" | "sleeping"`.
2. In `training/eval_bridge.py`:
   - Pass valid ISO `at` timestamp on `plan` events so all 24 `plan` turns run cleanly.
   - Add `appraisal` real/empty/none metrics directly into `summary.json`.

### Step B — Stage 3 Behavioral Modeling Pass (3B Mobile Target)
- **Base:** `merged_model/Ministral-3-3B-Icarus-stage2.1` (32 training characters only; keep the 8 held-out characters untouched).
- **Target fixes (~600–800 `golem_loop.resolve()`-verified turns + 25% Stage 0 replay):**
  1. **Always-populated `appraisal`** on emotional/social turns (zero empty `{}`) so Golem's emotional engine runs continuously.
  2. **Causal `[THINK]` reasoning** explaining mind-vs-body / identity arbitration before emitting JSON.
  3. **Clean `body_check` ↔ `experience.stimulus` / `somatic_map` / `food_intake` / `activity` coupling** (target: raise first-pass rate from `30.8%` → `85%+` and real `appraisal` from `5.9%` → `70%+`).
- **Release Gate:** Re-run `training/eval_bridge.py` (`8 × 100` held-out turns) against the Stage 3 `Q4_K_M` GGUF and promote for mobile only if it beats `stage2.1` on first-pass reliability, emotional `appraisal` writeback, and `[THINK]` rate without regressing voice (`assistant_collapse <= 2%`, `opener_diversity >= 75%`).

### Step C — Later (Deferred Until Mobile 3B Is Shipped)
- **12B Home PC Tier:** Train a 12B Tier 1 base (e.g., QLoRA on RX 6800 XT) sharing the exact same Golem bundle format for heavy cards like Selene.
