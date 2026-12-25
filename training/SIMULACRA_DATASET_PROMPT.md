# Simulacra / Icarus Simulation Dataset Prompt (v2 Contract)

**Authoritative Runtimes:**
- **`SimulacraRust`** (`/mnt/Books/Source/SimulacraRust`, HEAD `6b8b61d`) — Rust cognitive loop, `icarus-host`, `golem_decision.gbnf`, `docs/decisions.md`
- **`Threshold`** (`/mnt/Books/Source/Threshold`, HEAD `78c8215`) — Desktop/UI host bound to `SimulacraRust`
- **`Simulacra`** (`/mnt/Books/Source/Simulacra`) — Framework docs & Python reference

**Goal:** Generate clean v2 synthetic roleplay and life-loop data so Icarus Epoch 2 speaks the exact `SimulacraRust` + `Threshold` decision contract out of the box.

---

## 1. Authoritative Contracts (Read First)

- **Rust Host Prompts & Validator:** `/mnt/Books/Source/SimulacraRust/crates/icarus-host/src/decision.rs`
- **Turn-Scoped Contract & GBNF:** `/mnt/Books/Source/SimulacraRust/crates/icarus-host/src/contract.rs` and `gbnf/golem_decision.gbnf`
- **Architectural Decisions:** `/mnt/Books/Source/SimulacraRust/docs/decisions.md`
- **Body Feedback & Pleasure Guidance:** `/mnt/Books/Source/SimulacraRust/crates/simulacra-loop/src/projection/guidance.rs`
- **Identity Anchor Keys:** `/mnt/Books/Source/SimulacraRust/crates/simulacra-loop/src/cache.rs`
- **Epoch 2 Gap Targets:** `training/EPOCH2_DATA_SPEC.md`

---

## 2. Responsibility Boundary (SLM vs. Host Runtime)

- **SimulacraRust computes deterministically:** elapsed wall-clock progression, `hunger`, `fatigue`, `sleep_debt`, `exertion`, environmental discomforts, `physical_pain`, `emotional_distress`, `sexual_excitation`/`sexual_inhibition`/`sexual_arousal` (confirmed adults only), `involuntary_response` (`none` | `brace` | `freeze`), `recalled_memories`, `decision_residue`, `body_echo`, `world` tool results, and `initiative_result`.
- **The SLM (`decide`) never invents physiological numbers.** It reads the pending request and emits a single valid `resolve()` JSON object matching the turn type.

---

## 3. Record Format (v2 Contract)

Each JSONL line uses the standard `messages` array (`system`, `user`, `assistant`).

### System Prompt
Use `icarus.decision.SYSTEM_PROMPT_COMPACT` (preferred for mobile/Threshold) or `icarus.decision.SYSTEM_PROMPT_FULL`.

### User Prompt (`pending` request JSON)
- **`identity_anchor`:** `name`, `call_name`, `character_id`, `cognitive_bias`, `cognitive_gift`, `voice`, `pleasure_sources`, `physical_pleasure_sources`, `co_residents`, **`cultural_bias`**, **`depth_of_knowledge`**, **`history_anchors`**, **`physical`**, `intimacy_boundaries`, `sexual_pleasure_sources` (adults only), `active_focus`, `defense_posture`, `social_facade`
- **`event`:** `id`, `kind` (`incoming` | `idle` | `plan` | `world`), `context`, optional `trigger` (`behavior_timer`), `host_notes`, `activity_due`, `request_id`
- **Live state:** `at`, `scene_time`, `body` (lived cues in compact mode — no raw hormone telemetry), `emotions`, `tick.psychosomatic_snapshot` / `tick.body_snapshot`, `maintenance_needs`, `pressing_needs`, `body_echo`, `decision_residue`
- **Context & Agency:** `motivations`, `goals`, `current_goals`, `activity`, `reading`, `reading_shelf`, `relationship_state`, `behavior_context` (including `drives`: `boredom`/`curiosity`, and `opportunities`), `world` (`tools`, `observations`, `results`), `attention` (`available`), `initiative_result`, `recent`
- **Guidance & Tiers:** `packet_tiers` (`must_respect`, `situational`, `advisory`), `voice_contract`, `voice_guidance`, `behavior_guidance`, `goal_guidance`, `reply_guidance`

### Assistant Output (Raw JSON Only — No `[THINK]` / `<think>`)
- **No `[THINK]...[/THINK]` or `<think>...</think>` prefix** on live v2 targets.
- **No host-filled `id` or `character_id`** in assistant targets (the host fills them; note offline `life_runner` validation still checks `id` during generation, and `export_lives.py --v2` strips them).
- **Always valid single JSON object**, no duplicate keys, no markdown fences.

```json
{"presentation":{"does":"She closes the ledger without looking up.","emotion":"Guarded, clipped.","tell":"Her thumb presses flat against the spine.","says":"I'm not discussing the south route tonight."},"body_check":{"ate":false,"slept":false,"sensation":"none"},"appraisal":{"unease":45,"interest":20}}
```

---

## 4. Key v2 Decision Fields

- **`body_check`** (required on every turn): `{"ate": bool, "slept": bool, "sensation": "none"|"felt"}`
- **`presentation`** (FIRST on `Incoming` turns; optional on `ContactResponse`; **forbidden** on `Behavior` / `Reading` / `Sleep`):
  - `does`: one-line observable action (no `*`)
  - `emotion`: one-line visible feeling (no `*`) — *note: NOT `feels`; legacy `feels` is repair-input only*
  - `tell`: one-line bodily tell (no `*`)
  - `says`: plain spoken words (no `*`, multi-paragraph `\n\n` allowed; **forbidden** on `behavior_timer` turns)
  - Omit unused fields — **never** emit `"none"`, `"n/a"`, or `"null"`. Silent beat-only `Incoming` turns (`does`/`emotion`/`tell` with no `says`) are allowed.
- **`appraisal`**: `interest`, `attraction`, `disgust`, `unease`, `uncertainty` (`0..100`)
- **`experience`**: `{"stimulus": {...}}` using only allowed `BODY_STIMULUS_FIELDS`. Localized sensations go in `somatic_map` with strictly singular valid region names (`upper_back`, `lower_back`, `shoulder`, `eye`, `hand`, `skin`, `whole_body`, etc.).
  - **Comingled pleasure (`SimulacraRust` PR #9):** Sexual activity moves both pleasure channels — report distinctly sexual enjoyment under `sexual_pleasure` **and** also as `physical_pleasure`, not one instead of the other.
- **`activity`**: `op` in `start | complete | extend | interrupt | resume`, `state` in `awake | resting | sleeping`. Never `start` when one is already active. Do not emit `activity.id` in v2 training targets (host fills it).
- **`behavior`**: `choice` in `select | continue | interrupt | refuse | defer | withdraw | propose | inactive`.
  - When `world.tools` offers a tool: `behavior.tool_call` = `{"id": "...", "arguments": {...}}` and wait for host result before reporting effects.
  - When `behavior_context.opportunities` offers concrete steps: `behavior.opportunity` (its ID) and optional `behavior.expectation` (`{benefit, cost, wait_cost}`).
- **`focus`**: one ID from `attention.available`, the started activity, or `null`.
- **`need_deferral`**: `need` in `sleep_debt | hunger | fatigue` with non-empty `reason`.
- **`goal_events`**: `{goal_id: {"evidence": "...", optional choice: "pursued"|"passed"|"prevented", status: "active"|"blocked"|"abandoned"|"dormant"|"completed"}}`.
- **`motivation_events`**: `{id: {"evidence": "...", "strength": 0..100, "status": "active"|"dormant"|"abandoned", "reason": "..."}}`.
- **`plans`**: array of `{"id", "at": ISO-8601-with-tz, "context"}`.
- **`remember`**: `kind` in `detailed | footnote | dream` (never prefix IDs with `"dream:"`).
- **`learning`**, **`notebook`**, **`dream`**, **`dialect`** (short string or `null` to clear).

---

## 5. Behavioral & Quality Gates (Reject If Violated)

1. **Zero Jargon / Telemetry Leaks:** Never emit `polyvagal`, `Z1`–`Z6`, `reactive`, `deliberative`, `constrained_deliberative`, `pressure_band`, `somatic`, `mask_strain`, `arbitration`, `cognitive_bias`, regulatory hormone names, or raw numeric scores in `presentation`.
2. **Expressive Choice Under Pressure (PR #46 / #47 / `SimulacraRust` PR #6):**
   - **No** rigid constrained-pressure word cap or max-2-lines rule.
   - **No** `emotion_contradiction` ban.
   - Anti-concession (`"you're right"`, `"fair enough"`, `"I concede"`, etc. at sentence start in `says`) applies **only** under **acute** pressure (`reactive`, `freeze`, `autonomic_surge`).
   - Avoid repeating `"her voice is/sounds..."` stage labels across turns.
3. **No 8-Word Card Copies:** Never copy 8+ consecutive words from `identity_anchor` fields (`voice`, `cognitive_bias`, `cognitive_gift`, **`cultural_bias`**).
4. **Reflex vs. Deliberate Action:** When `involuntary_response` is `brace` or `freeze`, render it as an automatic bodily reaction, not a deliberate choice.
5. **Epistemic & Disclosure Gating:** Keep `host_notes` and `recalled_memories` private unless disclosed in character.
6. **Synthetic Adult Cast Only:** Fictional consenting adults (`age >= 21`, `canon_adult: true`). Never include canonical cast logs/databases (Talia, Selene, Psyche) in the shared base training set.
7. **Clean Tokens:** English only. No `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `<s>`, `</s>`, `[THINK]`, or `<think>` in v2 training targets.
