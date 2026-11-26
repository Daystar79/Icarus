# Icarus

**An SLM host binding for Simulacra and Golem — giving virtual people wings so they are not tethered to cloud LLMs and can go with their people.**

## Goal

Icarus binds the [Simulacra / Golem](../Simulacra/README.md) cognitive and physiological runtime to Small Language Models (SLMs). Instead of relying on remote, cloud-hosted LLMs for the `decide(request)` host callback, Icarus aims to let persistent virtual individuals run locally on personal hardware, carry their continuity with them, and travel alongside the people they belong with.

## Relationship to Simulacra

Simulacra is intentionally **not copied** into this repository:

- **Core / Host boundary:** Simulacra owns the mind-body simulation, cognitive pipeline, schemas, and Golem SQLite runtime. Icarus is the downstream SLM host and binding layer.
- **No drift:** Simulacra is actively maintained in its sibling repository (`../Simulacra`). Referencing it externally avoids maintaining diverging copies.
- **Configuration:** By default, Icarus expects Simulacra at `../Simulacra` (overridable via `SIMULACRA_PATH`). When Icarus is ready for standalone distribution, Simulacra can be pinned as a Git submodule or packaged dependency.

## Status

Initial repository setup.
