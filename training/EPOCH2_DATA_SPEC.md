# Icarus Epoch 2 (v2 Contract) — Synthetic Data Spec

Goal: Fill the exact schema and depth gaps found in Epoch 1 (`data/processed/train.jsonl`)
without discarding Epoch 1's voice and grounding.

Output JSONL location to mix into `data/processed_v2/train.jsonl`:
- Each line: `{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}`
- System prompt: `icarus.decision.SYSTEM_PROMPT_COMPACT` (or `SYSTEM_PROMPT_FULL`).
- **No `[THINK]...[/THINK]` or `<think>...</think>` prefix** on live-turn targets.
- **No host-filled `id` or `character_id`** in assistant JSON.
- **Always valid single JSON object** — no duplicate keys, no markdown code fences.

## Hard Rules for Every Synthetic Example

1. `body_check` is **always** present and signed honestly: `{"ate": bool, "slept": bool, "sensation": "none"|"felt"}`.
2. On `Incoming` turns:
   - `"presentation"` is **always present and placed FIRST**.
   - Separate optional fields: `"does"` (one line, no `*`), `"emotion"` (one line, no `*`), `"tell"` (one line, no `*`), `"says"` (plain spoken words, no `*`, multi-paragraph `\n\n` allowed).
   - **Omit** unused optional fields — **never** emit `"none"`, `"n/a"`, or `"null"`.
   - Include **silent beat-only** `Incoming` turns (e.g. `does` / `emotion` / `tell` with no `says`).
   - Legacy `"feels"` is accepted only as a repair input; do not generate new `"feels"` examples.
3. On `goal_events.<id>` and `motivation_events.<id>`:
   - Always include non-empty `"evidence"`.
   - Valid `goal_events` `choice`: `"pursued" | "passed" | "prevented"`; `status`: `"active" | "blocked" | "abandoned" | "dormant" | "completed"`.
   - Valid `motivation_events` `status`: `"active" | "dormant" | "abandoned"`; `strength`: integer `0..100`.
4. On `need_deferral`: `need` is strictly `"sleep_debt" | "hunger" | "fatigue"` with non-empty `"reason"`.
5. On `behavior`: `choice` is strictly `"select" | "continue" | "interrupt" | "refuse" | "defer" | "withdraw" | "propose" | "inactive"`.
6. On `activity`: `op` is strictly `"start" | "complete" | "extend" | "interrupt" | "resume"`. Do NOT include `activity.id` (host fills it).
7. On `remember`: `kind` is strictly `"detailed" | "footnote" | "dream"`. Never use a `"dream:"` ID prefix.
8. On `plans`: array of objects with `"id"`, ISO-8601 timezone-aware `"at"`, and `"context"`.
9. **Synthetic characters only.** Never copy Talia, Selene, or Psyche turns/memories/DBs.

## Target Counts to Generate (Epoch 2 Gap Fill)

| Category | Epoch 1 count | Target new examples |
|---|---:|---:|
| `presentation` with `emotion` + `tell` (separate fields) | 0 | 400–600 |
| `presentation` silent beat-only `Incoming` turns | 0 | 100–150 |
| `presentation` multi-paragraph `says` (plain, no `*`) | 0 | 200–300 |
| `motivation_events` | 0 | 250–350 |
| `plans` | 0 | 200–250 |
| `dialect` (adopt, omit to keep, or `null` to clear) | 0 | 100–150 |
| `world` / `behavior.tool_call` (PR #43) | 0 | 100–150 |
| `drives` (`boredom`/`curiosity` context, PR #44) | 0 | 100–150 |
| `focus` (foreground attention, PR #45) | 0 | 100–150 |
| `opportunities` (`behavior.opportunity` + `expectation`, PR #48) | 0 | 150–250 |
| `reading` turns (`learning` + `notebook`) | 0 | 200–300 |
| `remember` (`detailed`, `footnote`, `dream`) | 15 | 250–300 |
| `sleep` turns with dreams (`activity.state == "sleeping"`) | 221 | 150–200 |
| Deep lived-in packets (8K–16K tokens) | 0 | 200–300 |
| Clean general chat / prose (voice flexibility) | ~1,010 | keep ~15–20% |

> **SimulacraRust (`6b8b61d`) & Threshold (`78c8215`) alignment:**
> - `presentation` uses **`does`**, **`emotion`**, **`tell`**, **`says`** (legacy `feels` converts on repair only).
> - No rigid constrained-pressure word cap or max-2-lines rule, and no `emotion_contradiction` ban. Let vocal changes show in how the words come out; avoid repeating `"her voice is/sounds..."` stage labels across turns. Anti-concession applies only under **acute** pressure (`reactive`, `freeze`, `autonomic_surge`).
> - `identity_anchor` now carries `cultural_bias`, `depth_of_knowledge`, `history_anchors`, and `physical` (do not leak 8+ consecutive words from `cultural_bias` or other anchor text).
> - **Comingled pleasure (PR #9):** Sexual activity moves both pleasure channels — report distinctly sexual enjoyment under `sexual_pleasure` **and** also as `physical_pleasure`, not one instead of the other.
> - `focus` accepts one ID from `attention.available`, the started activity, or `null`.

## Suggested Workflow

1. Baseline already ready via:
   ```bash
   python3 training/upgrade_dataset_v2.py
   ```
2. Save new synthetic JSONL batches under `training_data/epoch2_gaps/`.
3. Merge `data/processed_v2/train.jsonl` + `training_data/epoch2_gaps/*.jsonl` (shuffled, 95/5 split).
4. Dry-run & launch:
   ```bash
   ./training/run_epoch2.sh --dry-run
   ./training/run_epoch2.sh
   ```
5. Merge & quantize to a new GGUF (don't overwrite Epoch 1 until Hestia tests pass):
   ```bash
   python3 training/merge_and_export.py --adapter checkpoints/qwen3-4b-icarus-lora-v2
   ```
