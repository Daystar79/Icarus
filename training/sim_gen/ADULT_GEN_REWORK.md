# Adult scenario generator rework

Scope: secondary training data for the **explicit portion only**. Slice-of-life data is already done. Don't add non-sexual or "balance" scenes.

Files: `training/sim_gen/adult_scenarios.py`, `training/sim_gen/run_adult_gen.py`, `training/prepare_dataset.py`.
Engine: `/mnt/Books/Source/SimulacraRust` (the Icarus data was made with it).
Current state: pass-1 fixes are applied and uncommitted. The originals are in `training/sim_gen/.bak-2027-01-01/`.

## Core problem

`body_state` is still written by hand for 11 fixed beats, so the model learns a script instead of the live loop. Every row should be **a real engine packet paired with her decision**.

## 1. Put the engine in the loop (main change)

- [ ] Find a way to step SimulacraRust one turn at a time from Python: load a character from a card, feed an incoming event, resolve it, read the decision packet, apply a decision, and advance time. Reuse whatever path already produced the existing Icarus data, if one exists. If no steppable entry point exists, add the smallest CLI/JSON-over-stdin bin that provides one. Don't fake the engine in Python.
- [ ] A scenario provides only a **seed**: the setting, the dynamic, the partner, and the opening situation.
- [ ] The loop for each turn:
  1. The partner's turn is sent to the engine as an event.
  2. The engine resolves it (stimuli, appraisal, body update).
  3. The teacher model writes her decision from the **resolved** packet. This is the training target.
  4. The decision is validated against the engine's result.
  5. The decision is applied, and the next turn starts.
- [ ] The scene ends when her state or her decision ends it, or when it hits the max turn count.
- [ ] The partner's turns come from a policy (the teacher or templates) that reacts to her last reply and varies by card.

## 2. Rules learned from running Talia live

- [ ] **The body resolves before the reply.** A reply is never generated before the engine resolves the turn. A real bug came from an orgasm being registered after the reply was already written.
- [ ] **State builds across turns.** Arousal and pleasure accumulate. She peaks, slows, stops, or declines when her state says to, never because a beat tells her to. Recovery and the refractory period come from the engine.
- [ ] **She owns her body.** If the partner narrates her outcome ("you come", "you love it"), the engine and her state still decide. She can contradict it or refuse.
- [ ] **body_check must match the engine.** Check channels such as ate, slept, sensation, and peaked against what the engine actually did. On a mismatch, reject and regenerate. Don't patch the decision.
- [ ] **Explicit depiction must be enabled explicitly, with the scene characters set.** In Python Simulacra, `--depiction explicit` without `--scene-characters` silently fell back to SFW. Check SimulacraRust for the same trap.
- [ ] **Stimulus scoring must be grounded.** The host once under-scored food. Map partner actions to engine stimuli consistently.
- [ ] **Output shape:** what she does (grounded in the body packet), then what she says. One reply per turn, after the engine resolves.

## 3. Consent and age (the hard line)

- [ ] Both participants must be canon adults (`canon_adult: true`, with an explicit age), and the partner is a named adult card.
- [ ] No "no refusal" pressure in the prompts. Her card and state decide whether she initiates, agrees, sets the pace, or declines.

## 4. Remove the answer key from the input

- [ ] Scene notes only describe the scene. Rules such as `peaked=true`, `sensation='felt'`, and which stimulus keys apply belong in the validator only, never in `scene_note` in the training input.
- [ ] Delete the hand-authored `body_state` and the per-beat expected values.

## 5. Keep from pass 1

- [ ] The validator rejects assistant/meta phrasing ("As an AI", disclaimers), fade-to-black, moralizing, each card's `forbidden_phrases`, and a missing `[THINK]` when `require_think` is set.
  - [ ] Loosen the moralizing filter: it currently rejects an in-character "you shouldn't".
- [ ] Resume rebuilds `recent` from the saved rows, records failed turns, and trims a truncated last line.
- [ ] A run exits non-zero when any turn failed.
- [ ] Reject duplicate `--backends` and lock each output file.
- [ ] The task label is `sim_decide`.
- [ ] `prepare_dataset.py --include-adult` pulls in `data/raw/adult_gen_*.jsonl`, and the default inputs stay unchanged.

## 6. Data and cards

- [ ] Move the old-format smoke rows (3 each) out of `data/raw/adult_gen_codex.jsonl` and `adult_gen_grok.jsonl` before a full run.
- [ ] Fill in the intimacy fields on the cards. Right now every card has `sexual_drive_baseline: 50` with empty `sexual_pleasure_sources` and `intimacy_boundaries`, so those fields give the model no variation.
- [ ] Vary the setting, dynamic, and wording for each card.
- [ ] Optional: add adult-gen support to `manage_gen.sh`.

## 7. Tests (no paid model calls, no GPU)

- [ ] Stub the teacher with a deterministic responder.
- [ ] Run 2 full scenes for 2 cards through the real engine and confirm that arousal and pleasure rise across turns, that a peak happens only when the engine reports one, and that recovery follows.
- [ ] Confirm that a mismatched body_check is rejected, that a partner-narrated orgasm doesn't force one, and that depiction is explicit.
- [ ] The existing Icarus tests still pass.
