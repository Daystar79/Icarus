# Icarus — LLM Training, Export & Host App Runtime Breakdown

## 1. Where Time Goes (Training vs. Standalone Host App)

What is running right now is **Tier 2 Per-Character LoRA Fine-Tuning** — an **offline, one-time (or occasional) GPU job** on your desktop, completely separate from runtime inference.

| Phase | Where it runs | How often | Time on RX 6800 XT | Artifact produced |
| :--- | :--- | :--- | :--- | :--- |
| **1. Tier 1 Base SFT** *(already done)* | Desktop GPU | Only when you expand the shared synthetic dataset | ~1–4 hrs (scales with dataset size) | `icarus-base-q4_k_m.gguf` (~2.0 GB) |
| **2. Tier 2 Character LoRA** *(running now)* | Desktop GPU | Once per character (or rarely, to bake in a long arc) | **~35–40 min** for 99 turns × 3 epochs (~13 min/epoch) | `checkpoints/selene-lora/` |
| **3. GGUF Export** *(next)* | Desktop CPU | Immediately after training | **~30 sec** (LoRA GGUF) or **~2–3 min** (merged Q4_K_M) | `selene-lora.gguf` (~40 MB) or `icarus-selene-q4_k_m.gguf` |
| **4. Host App Runtime** *(desktop / Android)* | In-process `llama.cpp` (no server) | Every turn | **~1 sec load, real-time replies** | Reads `.gguf` + Golem `runtime.sqlite3` |

### Key Takeaways for the Standalone Host App
- **Your future host app never trains.** It simply bundles or loads the finished `icarus-base-q4_k_m.gguf` (+ optional `selene-lora.gguf`) directly inside embedded `llama.cpp` in-process, with no separate LLM server required.
- **Day-to-day memories live in Golem's SQLite database (`runtime.sqlite3`), not in retraining.** You only run the ~40-minute Tier 2 LoRA step when you want to bake a character's deeper voice, cadence, and phrasing habits into weights.
- **Tier 1 / Tier 2 isolation:** `icarus-base-q4_k_m.gguf` stays strictly cast-agnostic (synthetic adult characters + Stage 0 replay). Per-character LoRA weights stay isolated in their own adapter/merge.

### CPU and Mobile Runtime Notes

- Local loopback endpoints enable split-cache requests by default. Icarus separates the slow-changing character prefix from per-turn state and asks llama.cpp to reuse the matching KV-cache prefix. Set `ICARUS_SPLIT_CACHE=0` to disable it. This reduces repeated prefill work; it does not increase token-generation throughput.
- The Python host requests streamed completion chunks by default (`ICARUS_STREAMING=0` or `--no-stream` disables it). Chunks are delivered as they arrive and assembled before final decision validation, so applications can show generation progress while the schema and safety checks still run on the complete response.
- Use a 64K server context for the full Golem request: `--ctx-size 65536`. Context size is a server setting, separate from Icarus's output-token ceiling. Reduce it on memory-constrained devices if the selected model and KV-cache type require too much RAM.
- The default output ceiling is 512 tokens (`ICARUS_MAX_TOKENS` overrides it). Keep the ceiling close to the longest valid decision the app needs, since generation time scales with emitted tokens.
- For embedded mobile inference, CPU speed is mainly determined by llama.cpp build options, model quantization, and the device's thread and memory bandwidth. The Python host only prepares requests; its optimizations cannot replace tuning the in-process native runtime on each target device.
- `python3 -m unittest discover -s tests -v` automatically starts a CPU-only `llama-server` integration smoke test when the server binary and default Qwen3 Q4 GGUF are present. Set `ICARUS_TEST_SLM_MODEL` and `ICARUS_TEST_LLAMA_SERVER` to override their paths, or `ICARUS_RUN_LOCAL_SLM_TESTS=0` to skip the real-model test.

---

## 2. Current Selene Tier 2 LoRA Run

- **Source archive:** `/home/daystars/Downloads/selene/profile/runtime.sqlite3` (99 resolved turns, 0 rejected)
- **Prepared dataset:** `runtime/selene_tier2/` (`110` train = 90 Selene + 20 Tier 1 anchor, `9` val)
- **Base weights:** `merged_model/Ministral-3-3B-Icarus/`
- **Output adapter:** `checkpoints/selene-lora/` (`16.8M` trainable params, `0.44%` of model)
- **Hyperparameters:** `r=8`, `alpha=16`, `lr=1e-4`, `epochs=3`, `batch_size=1`, `grad_accum=8`, `max_seq_len=2048` (42 optimizer steps, ~62s/step)

---

## 3. Local Runtime Commands (`llama-server` + `icarus.loop_host`)

### Launch `llama-server` on RX 6800 XT (Vulkan0)
```bash
llama-server \
  --device Vulkan0 \
  --model /mnt/Books/Source/Icarus/icarus-base-q4_k_m.gguf \
  --chat-template-file /mnt/Books/Source/Icarus/training/chat_template.jinja \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 65536 \
  --n-gpu-layers 99 \
  --alias icarus-ministral-3b
```

### Interactive Chat with Selene (GBNF grammar + KV-cache split)
```bash
python3 -m icarus.loop_host \
  --slm-url http://127.0.0.1:8080/v1 \
  --model icarus-ministral-3b \
  --use-grammar \
  --split-cache \
  --show-think \
  chat --db ./runtime/selene/runtime.sqlite3 --character-id selene
```
