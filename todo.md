# Icarus — TODO

## Runtime & Loop Fixes (3B Phone / Demo Target)
- [ ] **Handle unresolved & quiet-wake backlog cleanly in code:** Prevent `chat` in `icarus/loop_host.py` (and the Rust runtime) from dumping multiple catch-up/quiet-wake replies onto the first user message turn; ensure quiet wakes resolve silently without emitting spoken chat replies.
- [ ] **Tighten cross-turn repetition handling:** When repetition retries trigger on the 3B model (e.g., sticky closing phrases like `"and tell me what you have been doing since we last spoke"`), explicitly ban the repeated phrase in the retry prompt and tune DRY / presence / frequency penalties so the model breaks out of the loop instead of falling back after max retries.
- [ ] **Audit quiet-wake drift:** Keep quiet-wake prompts and training examples action-focused so the 3B model doesn't drift into surreal/unanchored text when waking without a user message.

## Portable Runtime
- [ ] **Complete Rust portable layer (`rust/crates/icarus-core`, `rust/crates/icarus-cli`):** Support portable character bundles (`character.yaml`, `character_log.yaml`, `runtime.sqlite3`, GGUF) for phone/mobile and demo deployments with the 3B `Q4_K_M` model.

## Home PC Model
- [ ] **Build 12B model for home PC:** Fine-tune and quantize a 12B `Q4_K_M` (~7–8 GB) model for the RX 6800 XT (16 GB VRAM) using the same shared character bundle format so characters run on 12B at home and travel on 3B on phone.
