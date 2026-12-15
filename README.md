# Icarus

**An SLM host, persistent loop, and portable Rust runtime for Simulacra — giving virtual people wings so they are not limited to cloud LLMs and can go with their people.**

## Architecture

Icarus treats [Simulacra](../Simulacra/README.md) as a single external core mind-body engine (`SIMULACRA_PATH`, default `../Simulacra`) and provides three layers on top of it:

1. **SLM & Training Layer ([training/](training/))**
   - Targets the uncensored base model `mistralai/Ministral-3-3B-Base-2512` (local weights in `../CustomModel/base_model/Ministral-3-3B-Base/`).
   - Generates multi-day synthetic consenting-adult (`age >= 21`, `canon_adult: true`) Simulacra lives via [life_runner.py](training/life_gen/life_runner.py) and [run_life_gen.sh](training/life_gen/run_life_gen.sh), then exports SQLite databases (including auto-compacted `request_archive` entries) via [export_lives.py](training/life_gen/export_lives.py).
   - Also supports exporting standalone Simulacra SQLite databases via [export_golem_logs.py](training/sim_gen/export_golem_logs.py).
   - Validates, mixes with Stage 0 general-chat replay, trains LoRA with multi-turn assistant loss masking, and merges/quantizes to GGUF (`Q4_K_M`, ~2.1 GB).

2. **Persistent Loop Host ([icarus/](icarus/))**
   - Binds Simulacra's `wake_character(db, decide, ...)` directly to a local SLM (`llama-server`, LM Studio) or OpenAI-compatible endpoint.
   - Supports request compaction, Simulacra's `split_cache=True` KV-cache prefix splitting, optional `[THINK]...[/THINK]` parsing, GBNF grammar-constrained JSON decoding ([golem_decision.gbnf](icarus/gbnf/golem_decision.gbnf)), `body_check` / `need_deferral` / `behavior` validation, and automatic retries.
   - CLI commands: `init`, `wake`, `chat`, `daemon`, and `health`.

3. **Rust Portable Layer ([rust/](rust/))**
   - Cargo workspace (`icarus-core` and `icarus-cli`) for lightweight, native, FFI-ready character bundles (`character.yaml`, `runtime.sqlite3`, optional legacy `character_log.yaml`, and local GGUF) targeting desktop and mobile portability.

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

### Generate multi-day synthetic Simulacra lives
```bash
./training/life_gen/run_life_gen.sh --dry-run
PROVIDER=agy-cli DAYS=7 WORKERS=2 ./training/life_gen/run_life_gen.sh
```

### Export existing Simulacra SQLite logs for training
```bash
python3 training/sim_gen/export_golem_logs.py --db-dir /path/to/simulacra/dbs --out training_data/simulacra_export.jsonl --compact-ratio 0.80
```
