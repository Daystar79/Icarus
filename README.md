# Icarus

**An SLM host, persistent loop, and portable Rust runtime for Simulacra / Golem — giving virtual people wings so they are not limited to cloud LLMs and can go with their people.**

## Architecture

Icarus treats [Simulacra / Golem](../Simulacra/README.md) as a single external core mind-body engine (`SIMULACRA_PATH`, default `../Simulacra`) and provides three layers on top of it:

1. **SLM & Training Layer ([training/](training/))**
   - Targets the uncensored base model `mistralai/Ministral-3-3B-Base-2512` (local weights in `../CustomModel/base_model/Ministral-3-3B-Base/`).
   - Exports existing Simulacra / Golem SQLite databases and logs via [export_golem_logs.py](training/sim_gen/export_golem_logs.py) into mobile-compacted `sim_decide` training records.
   - Supports generating additional consenting-adult (`age >= 21`, `canon_adult: true`) roleplay training episodes via [sim_arena.py](training/sim_gen/sim_arena.py) against an OpenAI-compatible teacher endpoint (such as Grok Build / xAI `https://api.x.ai/v1`).
   - Validates, mixes with Stage 0 general-chat replay, trains LoRA with multi-turn assistant loss masking, and merges/quantizes to GGUF (`Q4_K_M`, ~2.1 GB).

2. **Persistent Loop Host ([icarus/](icarus/))**
   - Binds `golem_loop.wake_character(db, decide, ...)` directly to a local SLM (`llama-server`, LM Studio) or OpenAI-compatible endpoint.
   - Supports request compaction, Golem's `split_cache=True` KV-cache prefix splitting, optional `[THINK]...[/THINK]` parsing, GBNF grammar-constrained JSON decoding ([golem_decision.gbnf](icarus/gbnf/golem_decision.gbnf)), and automatic validation retries.
   - CLI commands: `init`, `wake`, `chat`, and `daemon`.

3. **Rust Portable Layer ([rust/](rust/))**
   - Cargo workspace (`icarus-core` and `icarus-cli`) for lightweight, native, FFI-ready character bundles (`character.yaml`, `character_log.yaml`, `runtime.sqlite3`, and local GGUF) targeting desktop and mobile portability.

## Quickstart

### Run tests
```bash
python3 -m unittest discover -s tests
cargo test --manifest-path rust/Cargo.toml
```

### Run a persistent character against a local SLM (`llama-server`)
```bash
python3 -m icarus.loop_host init --db ./runtime/talia.sqlite3 --card ../Simulacra/Characters/_template.yaml
python3 -m icarus.loop_host --slm-url http://127.0.0.1:8080/v1 --model icarus-ministral-3b --use-grammar chat --db ./runtime/talia.sqlite3
```

### Export existing Simulacra / Golem SQLite logs for training
```bash
python3 training/sim_gen/export_golem_logs.py --db-dir /path/to/golem/dbs --out training_data/golem_export.jsonl --compact-ratio 0.80
```

### Run adult-character roleplay generation against Grok Build (xAI API)
```bash
export XAI_API_KEY="your-key"
python3 training/sim_gen/sim_arena.py batch \
  --cards-dir training/sim_gen/cards \
  --scenarios training/sim_gen/scenarios.jsonl \
  --out-dir ./runtime/sim_runs \
  --api-base https://api.x.ai/v1 \
  --model grok-3
```
