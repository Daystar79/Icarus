# Native Golem Migration Inventory

Initial read-only inventory for planning the native Rust migration. The Python source under `../Simulacra/scripts/` remains authoritative and must not be modified. This inventory identifies the current boundaries; parity details still need to be established from the existing fixtures and tests before porting each module.

## Current Icarus Rust foundation

- Workspace currently contains `icarus-core` and `icarus-cli` only.
- `icarus-core` depends on `serde` and `serde_json`; it contains character bundle validation and decision parsing/contracts.
- No native Golem computation, persistence, Python binding, inference, or runtime crate exists yet.
- The user's proposed `golem-core`, `golem-runtime`, `golem-storage`, optional `golem-python`, and CLI split is a useful starting point; crate boundaries should follow observed dependencies and avoid unnecessary fragmentation.

## Authoritative Golem module map

| Module | Current responsibility / boundary | Migration notes |
| --- | --- | --- |
| `golem_physiology.py` | Constants/calibrations, adult profile checks, somatic profile and telemetry, sleep excitation, signal combination, clamping, pleasure and distress recovery helpers | First low-dependency computational layer. Preserve constants, Python rounding/truncation, clamping, missing vs explicit-zero behavior, and adult safeguards exactly. |
| `golem_time.py` | Event-time parsing, elapsed-time calculation, sleep-stage selection | Good early port target; requires explicit UTC/time-zone parity and injectable clock around callers without changing current semantics. |
| `golem_somatic.py` | Realm parsing, deterministic cue selection, body-region maps, arousal sensations, stimulus-to-body mapping, body cue construction | Depends on physiology helpers and hashing/ordering. Preserve exact hash inputs and tie ordering. |
| `golem_stages/intake.py` | Event intake, elapsed-time and carried-state setup, appraisal/pain/distress recovery | Depends on physiology and time; establishes typed stimulus and tick context needs. |
| `golem_stages/maintenance.py` | Hunger, fatigue, sleep, exertion, exposure, pleasure and physiological maintenance | Depends on calibration, adult validation and physiology constants. |
| `golem_stages/autonomic.py` | Autonomic activation and recovery responses | Depends on activation recovery constants and clamping. |
| `golem_stages/staging.py` | Stage context / realm focus preparation | Uses somatic realm parsing; preserve exact normalized data and defaults. |
| `golem_stages/affect.py` | Appraisal and affect signal decay/recovery | Depends on appraisal half-lives; distinguish new stimulus from carried emotional state. |
| `golem_stages/arbitration.py` | Drive generation, salience, bias/masking/friction and regime arbitration | Keep Golem's outputs as pressures/results; do not replace Simulacra choice resolution. Preserve stable sorting, tie breaks and trace order. |
| `golem_stages/adult.py` | Adult-specific physiological responses and safeguards | Requires complete age/canon-adult behavior parity; never weaken safeguards. |
| `golem_stages/presentation.py` | Final physiological/somatic presentation and body cues | Consumes outputs of most earlier stages; later computational migration target. |
| `golem.py` | Calls stages in fixed order and finalizes tick result | Orchestration port after stage functions; preserve execution order and rule traces. |
| `golem_cards.py` | YAML card defaults, validation/repair/migration, selected-card resolution, log overlay | Configuration compatibility boundary. Retain unknown fields and original card reference; cache only validated data. YAML semantics need fixture coverage. |
| `golem_memory.py` | Cue extraction, authored memory recall/addition, conversation intent | Memory semantics are distinct from transient runtime context; coordinate with loop recall interfaces. |
| `golem_logs.py` | Locked/atomic log updates, memory mirroring and pressure commits | File persistence boundary; preserve locking and crash-safe write behavior if still used by native runtime. |
| `golem_loop.py` | Character initialization, transactions, event queue/wake lifecycle, decision boundary and CLI | Large integration layer; keep decision resolution externally supplied and preserve `resolve()` contracts. |
| `golem_loop_modules/db.py` | SQLite locking, schema setup, pending logs, event compaction, duplicate/completed-event checks, database paths | Storage migration needs existing database fixtures and schema audit first; no schema redesign by default. |
| `golem_loop_modules/cache.py` | Realm/character cache, runtime config, identity anchor and cue extraction | Configuration/runtime state boundary; separate immutable card-derived config from evolving state. |
| `golem_loop_modules/lifecycle.py` | Enqueue, recent events, body tick, appraisal application, decision resolution, idle advance | Central runtime lifecycle and integration with computational core. Port after core parity and persistence contract are known. |
| `golem_loop_modules/projection.py` | Event projection, relationship target, prompt/request projection, expression guidance and prompt-cache split | Request/context projection; preserve JSON contracts and leave LLM decision-making outside Golem. |
| `golem_loop_modules/activities.py` | Active activity and schedule/application of activity decisions | Persistence/lifecycle subdomain; preserve event revisions and due-time behavior. |
| `golem_loop_modules/recall.py` | Memory schema/indexing, ranking, notebook use | Existing memory database compatibility; test selection/ranking exactly. |
| `golem_loop_modules/learning.py` | Expectations, learned observations and episode/memory recall | Preserve scoring, tokenization, limits, ordering and history windows. |
| `golem_loop_modules/dreams.py` | Dream opportunities, waking traces, recollection and turn completion | Lifecycle extension coupled to memory and event processing. |
| `goal_evolution.py`, `validate_state.py`, realm data and schemas | Goal updates, state validation, realm/config inputs | Transitive dependencies that must be included in the complete interface/config inventory; not yet mapped function-by-function. |

## Observed stage order

`golem.run_golem` imports and invokes intake, maintenance, autonomic, staging, affect, arbitration, adult, and presentation stages, then finalizes the tick. Preserve this order and the rule execution trace as exact parity surfaces.

## Suggested implementation sequence

1. Capture current public interfaces, constants, transitive dependencies, sample cards/state, and existing Python tests as parity fixtures (read-only against Simulacra).
2. Define typed config/state/stimulus/result structures with round-trip serialization and unknown-field retention.
3. Port pure helpers first: physiology and time, then somatic mapping; establish differential comparisons before stage migration.
4. Port stages in observed order and compare intermediate state plus rule traces against Python.
5. Port orchestration and only then migrate persistence/lifecycle, preserving SQLite schema and event semantics.
6. Add optional PyO3 and Icarus integration after the native core and storage boundaries stabilize.

## Environment and scope constraints observed

- The available writable workspace is `docs/agents`; repository-root and sibling Simulacra files are outside the current writable roots. This inventory is therefore the first concrete artifact. Implementation files will require an authorized writable checkout/root before source changes can be made.
- No code or data in `../Simulacra` was changed.
