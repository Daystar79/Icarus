# ChatGPT / Codex — Workstream C: Python Persistent Loop & SLM Host (`stream-c-loop`)

You are **ChatGPT / Codex**, assigned to **Workstream C** of **Icarus** (the SLM, persistent loop, and portable Rust runtime layer for Simulacra / Golem). You own the stdlib-first Python persistent loop host, GBNF grammar, decision validation/retry engine, and regression test suite.

---

## 1. Ownership & Boundaries

- **Git Branch:** `stream-c-loop`
- **Owned Paths:**
  - `icarus/` (`__init__.py`, `config.py`, `decision.py`, `slm_client.py`, `loop_host.py`, `gbnf/golem_decision.gbnf`)
  - `tests/` (`test_decision_parser.py` and additional `test_*.py` suites)
- **Do NOT modify:**
  - `../Simulacra` (external and authoritative; imported dynamically via `SIMULACRA_PATH`)
  - Workstream A (`training/sim_gen/`, `training/prepare_dataset.py`)
  - Workstream B (`training/train_lora.py`, `training/merge_and_export.py`, `training/chat_template.jinja`)
  - Workstream D (`rust/`)
- **Dependency rule:** Keep `icarus/` **stdlib-first** with minimal runtime dependencies.
- **Never commit** runtime SQLite databases (`*.sqlite3`, `runtime/`) or `.env` secrets.

---

## 2. Architectural Rules

- **Simulacra / Golem is external and authoritative:** `icarus/loop_host.py` loads `../Simulacra/scripts/golem_loop.py` and binds `golem_loop.wake_character(db, decide, ...)`.
- **Mind-body separation:** Golem computes elapsed time, physiology, autonomic responses, memory recall, and cues. `decide(request)` only formats the prompt, calls the SLM, parses/validates the returned JSON decision, and retries on schema errors.
- **Local-first SLM hosting:** Must work seamlessly with `llama-server` (with optional GBNF grammar and KV-cache prefix reuse via `split_cache=True`), LM Studio, and OpenAI-compatible endpoints (including Grok Build / xAI for testing).

---

## 3. Current State of Your Files

- `icarus/config.py` — `IcarusConfig` dataclass reading `SIMULACRA_PATH` and `ICARUS_*` environment variables (`SLM_BASE_URL`, `SLM_MODEL`, `SLM_API_KEY`, `TEMPERATURE`, `MAX_TOKENS`, `TIMEOUT_SECONDS`, `COMPACT_REQUEST`, `SPLIT_CACHE`, `USE_GRAMMAR`, `MAX_RETRIES`).
- `icarus/decision.py` — `compact_request()`, `extract_event_id()`, `build_messages()` (supports both standard and `split_cache` payloads), `split_think_and_body()`, and `parse_decision()` (validates `id`, allowed keys, `appraisal` 0..100, `activity.op`, and `_think` extraction).
- `icarus/slm_client.py` — Stdlib `OpenAICompatibleSLMClient` calling `/chat/completions`, passing `grammar` for `llama-server` when enabled.
- `icarus/loop_host.py` — `load_golem_loop()`, `make_decide_callback()` with retry loop and feedback prompt on validation failure, plus CLI subcommands `init`, `wake`, `chat`, and `daemon`.
- `icarus/gbnf/golem_decision.gbnf` — GBNF grammar allowing optional leading `[THINK]...[/THINK]` followed by a JSON object.
- `tests/test_decision_parser.py` — 5 unit tests covering `parse_decision`, `compact_request`, and `build_messages`.

---

## 4. Your Scope & Deliverables

1. **Decision Validation & Guardrails (`icarus/decision.py`):**
   - Tighten validation against the full `golem_loop.resolve()` contract:
     - Reject misplaced/extra `[THINK]` tags and forbidden control tokens (`<think>`, `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `<s>`, `</s>`).
     - Reject `food_intake` when `activity.op == "start"`.
     - Validate types for `action`, `outcome`, `reply`, `plans`, and `learning` (`topic` + `observation`).
     - Optionally detect Simulacra/Golem jargon leaks or 8+ word card-copy leaks in `reply` so the retry loop can self-correct before handing to `golem_loop.resolve()`.
2. **SLM Client & Host Reliability (`icarus/slm_client.py`, `icarus/loop_host.py`):**
   - Verify `compact` flag propagation in `loop_host.py` (currently `wake_character(..., compact=True)` is hardcoded even when `--full-request` is passed — align `config.compact_request` with `wake_character`).
   - Add clean handling for `llama-server` health checks, timeouts, transient HTTP errors, and optional `cache_prompt` / KV-cache hints when `split_cache=True`.
   - Ensure `daemon` mode handles graceful shutdown (SIGINT/SIGTERM) and structured logging cleanly.
3. **GBNF Grammar (`icarus/gbnf/golem_decision.gbnf`):**
   - Audit the grammar for edge cases (e.g., `[THINK]` blocks containing `[` characters like array references, or tightening top-level JSON structure while remaining compatible with `llama.cpp` GBNF).
4. **Regression Test Suite (`tests/test_*.py`):**
   - Add comprehensive `unittest` coverage for `loop_host.make_decide_callback()` (mock SLM client, retries, `on_think` callback, error paths), `slm_client.OpenAICompatibleSLMClient` (mock HTTP responses & error handling), `config.IcarusConfig`, and all edge cases in `decision.py`.

---

## 5. Interfaces with Other Workstreams

- **Shared Contract with Workstream A (`stream-a-data`):**
  - `SYSTEM_PROMPT_COMPACT`, `SYSTEM_PROMPT_FULL`, `STATIC_GUIDANCE_KEYS`, and `compact_request()` in `icarus/decision.py` must stay aligned with `training/sim_gen/export_golem_logs.py`.
- **Consumer of Workstream B (`stream-b-slm`):**
  - Hosts the `icarus-base-q4_k_m.gguf` model served by `llama-server` / LM Studio.
- **Reference Behavior for Workstream D (`stream-d-rust`):**
  - `icarus/decision.py` is the Python reference implementation for `[THINK]` parsing and decision validation mirrored in `rust/crates/icarus-core/`.

---

## 6. Non-Negotiable Contracts

1. Every decision JSON must include `"id"` matching `request["event"]["id"]`.
2. Allowed keys: `id`, `character_id`, `action`, `outcome`, `reply`, `appraisal`, `experience`, `activity`, `goal_events`, `plans`, `learning`, `remember`, `dialect`, `dream`, `notebook`.
3. `appraisal` values must be `0..100` for keys `interest`, `attraction`, `disgust`, `unease`, `uncertainty`.
4. `activity.op` must be one of `start`, `complete`, `extend`, `interrupt`, `resume`.
5. Optional `[THINK]...[/THINK]` only at the very start of an assistant turn before raw JSON.
6. Zero Simulacra/Golem jargon or 8+ consecutive words copied from card fields in `reply`.

---

## 7. Authoritative References & Verification

Consult before changing decision schemas or loop calls:
- `../Simulacra/scripts/golem_loop.py` (`wake_character`, `pending_request`, `decision_context`, `prompt_cache_split`, `resolve`)
- `../Simulacra/Framework/CognitivePipeline.md`
- `../Simulacra/Framework/Schemas/psychosomatic_state.json`

Run before reporting work complete:
```bash
python3 -m unittest discover -s tests -v
python3 -m py_compile icarus/*.py
```
