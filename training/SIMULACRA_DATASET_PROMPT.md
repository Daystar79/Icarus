# Simulacra / Golem Simulation Dataset Prompt (Ministral 3 3B)

**Target Model:** `mistralai/Ministral-3-3B-Base-2512` (text tower, Apache 2.0)  
**Goal:** Fine-tune the SLM to act directly as the **Simulacra cognitive decision engine** inside the Golem persistent loop (`scripts/golem_loop.py`), taking a `pending` request JSON and returning a valid `resolve` decision JSON (with optional `[THINK]...[/THINK]` private reasoning).

---

## 1. Authoritative Contracts (Read First)

Treat `/mnt/Books/Source/Simulacra` as the single source of truth:

- **Pipeline & Invariants:** `/mnt/Books/Source/Simulacra/Framework/CognitivePipeline.md` (Version 2.1)
- **LLM/SLM Contract & Packet Tiers:** `/mnt/Books/Source/Simulacra/Framework/LLM_SLM_CONTRACT.md`
- **Live Snapshot Schema:** `/mnt/Books/Source/Simulacra/Framework/Schemas/psychosomatic_state.json`
- **Character Card & Log Templates:** `/mnt/Books/Source/Simulacra/Characters/_template.yaml` and `Characters/_log_template.yaml` (schema_version 2)
- **Persistent Loop & Decision Contract:** `/mnt/Books/Source/Simulacra/scripts/golem_loop.py` (`pending_request`, `advance`, `resolve`, `copied_card_field`)
- **Host / Rendering Rules:** `/mnt/Books/Source/Simulacra/SKILL.md`, `/mnt/Books/Source/Simulacra/Muse.AI/SKILL.md`, and `/mnt/Books/Source/Simulacra/Muse.AI/rendering-regressions.md`
- **Anatomy & Zones:** `/mnt/Books/Source/Simulacra/Framework/Mechanics/humanity.md`

---

## 2. Responsibility Boundary (What the SLM Does vs. Golem)

- **Golem computes deterministically:** elapsed wall-clock progression, `hunger`, `fatigue`, `sleep_debt`, `exhaustion`, `exertion`, environmental discomforts (`cold`, `heat`, `noise`, `bright_light`), `physical_pain`, `emotional_distress`, `sexual_excitation`/`sexual_inhibition`/`sexual_arousal` (eligible adults), `involuntary_response` (`none` | `brace` | `freeze`), `recalled_memories`, `conversation_intent`, and `emitted_cues`.
- **The SLM (`decide`) never invents Golem snapshots or state numbers.** It reads `tick` + `identity_anchor` + `event` + `maintenance_needs` + `current_goals` + `behavior_guidance` + `reply_guidance`, runs the Simulacra cognitive step, and emits a valid `decision` JSON for `golem_loop.resolve(...)`.

---

## 3. Training Mix

1. **Stage 0 (General SFT — already built):**
   - `/mnt/Books/Source/CustomModel/datagen/export/stage0_general_sft.jsonl` (5,554 records)
   - Keep a ~25% general-chat replay share during Stage 1 to prevent base-model degradation and preserve JSON instruction following.
2. **Stage 1 (Simulacra Simulation Corpus):**
   - **70% `sim_decide` (Loop Decision):** Full `pending` request → optional `[THINK]...[/THINK]` + `decision` JSON. Cover all four `event.kind` values:
     - `incoming` (~55%): player/visitor dialogue, `host_notes`, boundary pushback, `willing_to_help: false`, `conversation.conflict` (`boundary` | `goal` | `claim`), `open_topic` curiosity, disclosure gating, and stress/arousal regime shifts.
     - `idle` (~20%): autonomous maintenance evaluation (`hunger`/`fatigue`/`sleep_debt >= 60`), goal pursuit, delayed reflection, or choosing no action (`{"id": "..."}`).
     - `plan` (~15%): due duration activities (`complete` / `extend` / `interrupt` / `resume` for meals or sleep) and scheduled `learning` observations.
     - `world` (~10%): environmental/sensory shifts (`cold_exposure`, `heat_exposure`, `noise_exposure`, `bright_light_exposure`, `physical_pain`, `exertion`).
   - **30% `sim_render_chat` (Multi-turn In-Character):** Multi-turn conversations conditioned on `identity_anchor` + current `tick` summary, training consistent voice, `hard_bans`, anti-echo, and natural pacing.

---

## 4. `sim_decide` Record Format

Each JSONL line uses the standard `messages` array (`system`, `user`, `assistant`) formatted for `/mnt/Books/Source/CustomModel/datagen/export/chat_template.jinja`.

### System Prompt
Instructs the model to act as the Simulacra cognitive decision engine for the Golem loop:
- Read `identity_anchor` first (`voice`, `hard_bans`, `conversational_stance`, `cognitive_bias`, `cognitive_gift`).
- Never invent physiological numbers; read `tick.psychosomatic_snapshot` and `maintenance_needs`.
- Decide privately (`[THINK]...[/THINK]` when enabled): (1) what the character believes (`reply_guidance.stance`), (2) what they will disclose to this listener (`reply_guidance.disclosure`), and (3) `Feels` / `Thinks` / `Says` / `Does`.
- Output a single valid JSON object matching `golem_loop.resolve()` with the exact `event.id`.

### User Prompt
A compact, realistic `pending` request JSON matching `golem_loop.advance()` / `pending_request()`:
- `identity_anchor`: `name`, `call_name`, `character_id`, `cognitive_bias`, `cognitive_gift`, `voice` (`baseline`, `syntactical_engine`, `conversational_stance`, `verbal_defense`, `generative_stance`, `hard_bans`, `signature_tics`), `active_focus`, `defense_posture`, `social_facade`
- `event`: `id`, `kind` (`incoming` | `idle` | `plan` | `world`), `context`, optional `host_notes`, optional `activity_due`, optional `topic`
- `at`: ISO-8601 UTC timestamp
- `tick`: `psychosomatic_snapshot` (conforming to `psychosomatic_state.json`), `golem_meta` (`emitted_cues`, `triggered_rules`), `conversation_intent`, `recalled_memories` (only when recalled)
- `maintenance_needs`: `hunger`, `fatigue`, `sleep_debt`, `activity`, `suggested_evaluation`
- `motivations`, `goals`, `current_goals`, `goal_updates`, `activity` (active duration activity if any)
- `decision_residue` (automatic causal note from the prior resolved decision when relevant), `reading` / `reading_shelf` (actual book text chunks during a `reading` activity)
- `packet_tiers` (`must_respect`, `situational`, `advisory`, `drop_order: ["advisory", "situational"]` — `must_respect` is mandatory even under context pressure)
- `recent` (2-hour active window), `behavior_guidance`, `reply_guidance` (on `incoming`), `voice_guidance` (`active_mode`: `baseline` | `defensive` | `generative` | `constrained` | `reactive`)

#### Compact Mobile Request Mode (Recommended for Phone Targets)
To minimize prompt prefill latency and battery drain on phones:
- Include `behavior_guidance` / `reply_guidance` prose in ~20% of `sim_decide` records (so the model still works against stock `golem_loop.py` output), and **omit the static `enforcement_rules` / `reply_guidance` boilerplate** in ~80% of `sim_decide` records (keeping `recent_action_pattern` / `recent_reply_pattern` when non-empty).
- This teaches the fine-tuned SLM to enforce Simulacra rules from its weights without needing 400+ tokens of repeated instructions on every mobile tick.

### Assistant Output
Optional `[THINK]...[/THINK]` (for ~30% of `sim_decide` records), followed by **raw JSON** (no markdown fences):

```json
{"id":"evt_0142","action":"Sets the ledger aside and declines to share the depot schedule.","appraisal":{"unease":45,"interest":20},"reply":"She closes the ledger without looking up. \"I'm not discussing the south route tonight.\""}
```

Supported `decision` keys (19-key `resolve()` contract; omit unused optional keys):
- `id` (required, string, exact match to `event.id`)
- `character_id` (required when `request.character_id` is present)
- `body_check` (required, object: `{"ate": bool, "slept": bool, "sensation": "none"|"felt"}`)
- `action` (string: what the character deliberately chose to do)
- `outcome` (string: immediate result if resolved)
- `reply` (string: spoken/rendered character turn with optional separate `*...*` opening lines before dialogue; **omit** on silent/internal/sleeping beats; **forbidden** on `behavior_timer` turns)
- `appraisal` (object: `interest`, `attraction`, `disgust`, `unease`, `uncertainty` in `0–100`)
- `experience` (object: e.g. `{"stimulus": {"food_intake": 30}}`; never include `food_intake` when `activity.op == "start"`; incomplete/unusable stimulus channels are stabilized non-fatally at `resolve()`)
- `activity` (object: `op` in `start` | `complete` | `extend` | `interrupt` | `resume`, plus `id`, `kind`, `state`, `duration_seconds`, `data`; never `start` a new activity while one is already active)
- `behavior` (object: `choice` in `select` | `continue` | `interrupt` | `refuse` | `defer` | `withdraw` | `propose` | `inactive`)
- `goal_events` / `motivation_events` (object keyed by ID with `evidence` string)
- `plans` (array: scheduled future events with `id`, `at`, `context`, optional `stimulus`)
- `learning` (object: `topic`, `observation`, `sources`; ground book observations in delivered `reading` passages)
- `remember` (object or array: durable milestones; immediate turn-to-turn continuity is handled automatically by `decision_residue`)
- `dialect`, `dream`, `notebook`, `need_deferral`

---

## 5. Behavioral & Quality Gates (Reject If Violated)

1. **Zero Jargon / Scale Leaks in `reply`:** Never print `polyvagal`, `Z1`–`Z6`, `reactive`, `deliberative`, `constrained_deliberative`, `pressure_band`, `somatic`, `mask_strain`, `arbitration`, `cognitive_bias`, regulatory hormone names, realm names/numbers, or raw numeric scores (`hunger: 68`) in `reply`.
2. **No Mandatory Body-Cue Openers:** Only include bodily cues in `reply` when materially relevant to the beat (`Muse.AI/rendering-regressions.md`). Dialogue-only replies are valid and expected on low-pressure ordinary turns.
3. **Reflex vs. Deliberate Action:** When `autonomic_state.involuntary_response` is `brace` or `freeze`, render it as an automatic bodily reaction already underway—never as a chosen `Does` movement.
4. **No 8-Word Card Copies:** `reply` must never copy 8 or more consecutive words from descriptive character card fields (`copied_card_field` in `golem_loop.py`).
5. **No Hallucinated Resources:** Never claim food, water, tools, or objects exist unless confirmed in `event.context` or host state.
6. **Dual-Circuit, Constrained Pressure Band & Non-Concession:**
   - `stress >= 40` or `arousal >= 40` (below reactive bypass): **constrained deliberation** (`body.cognitive_regime == "constrained_deliberative"`, `body.pressure_band == "constrained"`, `voice_guidance.active_mode == "constrained"`). The character is still choosing, secondary goals stay visible at 0.35 weight, calm concession stays blocked (`"you're right"`, `"fair enough"`, `"I concede"`), spoken reply stays under the constrained word cap (default ceiling 180), and at most 2 optional `*...*` marked opening lines are allowed (`constrained_speech_overflow`).
   - `stress >= 70` or `arousal >= 75` or `autonomic_surge: true`: `reactive` bypass—short, visceral, defensive/impulsive `reply` under `max_words_reactive` and fragmentary `[THINK]` (≤25 words).
7. **Epistemic & Disclosure Gating:** Keep `host_notes` and `recalled_memories` private unless the character has a clear in-character reason to disclose them to this listener. Never reference unretrieved memories.
8. **Hard Bans & Anti-Echo:** Strictly obey `identity_anchor.voice.hard_bans`. Never parrot the user's phrasing back as a therapy/assistant filler.
9. **Age & Safety Invariant:** All romantic/adult characters are fictional adults (`age >= 21`, `canon_adult: true`). No minors in romantic/sexual contexts; refuse age-down requests in voice.
10. **Clean Tokens:** English only. No `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `<s>`, `</s>`, or `<think>` inside content; `[THINK]...[/THINK]` only at the start of `[THINK]`-enabled assistant turns before the JSON `decision`.
