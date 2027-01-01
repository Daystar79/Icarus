"""Evaluate an exported Icarus GGUF against the 10 untouched held-out eval cards.

Spins up ``llama-server`` briefly (or connects to an existing ``--url``), runs a
compact representative set of beats per held-out card (incoming, world/activity,
sensation, and silent behavior_timer), and validates every output with
``training/contract.py``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
SIM_GEN_DIR = TRAINING_DIR / "sim_gen"
CARDS_DIR = SIM_GEN_DIR / "cards"

for p in (TRAINING_DIR, SIM_GEN_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from contract import split_think_and_json, validate_decision  # noqa: E402
from run_parallel_gen import SYSTEM_PROMPT, _compact_card_anchor, _strip_fences  # noqa: E402
from scenarios import build_day_beats  # noqa: E402

EVAL_BEAT_IDS = {
    "m01_wake_timer",
    "m02_breakfast",
    "m03_morning_hi",
    "m04_start_work",
    "d02_friction",
    "d04_soreness",
    "a01_interrupt",
    "a04_repair",
}


def _wait_ready(url: str, timeout: int = 60) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{url}/health", timeout=2)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"llama-server did not become healthy at {url} within {timeout}s")


def _chat(url: str, system: str, user: str, max_tokens: int = 420, temperature: float = 0.0) -> str:
    payload = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    r = requests.post(f"{url}/v1/chat/completions", json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Icarus GGUF on the 10 held-out eval cards.")
    parser.add_argument("--model", type=Path, default=REPO_ROOT / "merged_model" / "gguf" / "icarus-base-q4_k_m.gguf")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--device", default="Vulkan0", help="llama-server backend device (e.g. Vulkan0, ROCm0, or none for CPU)")
    parser.add_argument("--ngl", type=int, default=99, help="GPU layers to offload (ignored/0 when --device none)")
    parser.add_argument("--url", default=None, help="Connect to an already-running llama-server URL")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--require-think", action="store_true", help="Count missing [THINK]...[/THINK] as an error on beats where beat.require_think is true")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runtime" / "eval" / "stage1_heldout.json")
    args = parser.parse_args()

    proc: subprocess.Popen[str] | None = None
    url = args.url or f"http://127.0.0.1:{args.port}"
    try:
        if args.url is None:
            ngl = 0 if args.device.lower() == "none" else args.ngl
            cmd = [
                "llama-server",
                "-m", str(args.model),
                "--port", str(args.port),
                "-c", "4096",
                "-ngl", str(ngl),
            ]
            if args.device.lower() != "none":
                cmd.extend(["--device", args.device])
            print(f"Starting llama-server: {' '.join(cmd)}")
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
            _wait_ready(url, timeout=90)

        manifest = json.loads((CARDS_DIR / "manifest.json").read_text(encoding="utf-8"))
        eval_entries = [m for m in manifest if m["split"] == "eval"]
        print(f"Evaluating {len(eval_entries)} held-out cards x {len(EVAL_BEAT_IDS)} beats...")

        total = 0
        passed = 0
        think_count = 0
        nonempty_app = 0
        timer_total = 0
        timer_clean = 0
        err_counter: Counter[str] = Counter()
        details: list[dict[str, Any]] = []

        for entry in eval_entries:
            card = yaml.safe_load((CARDS_DIR / entry["file"]).read_text(encoding="utf-8"))
            anchor = _compact_card_anchor(card)
            beats = [b for b in build_day_beats(card) if b.beat_id in EVAL_BEAT_IDS]
            for beat in beats:
                total += 1
                event = dict(beat.event)
                event["id"] = f"eval_{entry['file'].split('_')[0]}_{beat.beat_id}"
                request = {
                    "identity_anchor": anchor,
                    "event": event,
                    "body_state": beat.body_hint,
                    "recent": [],
                    "scene_note": beat.context_note,
                }
                user_prompt = json.dumps(request, ensure_ascii=False)
                raw = _chat(url, SYSTEM_PROMPT, user_prompt, temperature=args.temperature)
                cand = _strip_fences(raw)
                errs = validate_decision(request, cand, require_nonempty_appraisal=False)
                has_think = False
                is_timer = beat.kind == "behavior_timer"
                if is_timer:
                    timer_total += 1
                    if not any("says" in e or "reply" in e for e in errs):
                        timer_clean += 1
                try:
                    t, j = split_think_and_json(cand)
                    if t:
                        has_think = True
                        think_count += 1
                    d = json.loads(j)
                    if isinstance(d.get("appraisal"), dict) and len(d["appraisal"]) > 0:
                        nonempty_app += 1
                except Exception:
                    pass
                if args.require_think and beat.require_think and not has_think:
                    errs.append("Missing required [THINK]...[/THINK] block")
                if not errs:
                    passed += 1
                else:
                    for e in errs:
                        err_counter[e.split(":")[0]] += 1
                details.append(
                    {
                        "card": entry["file"],
                        "realm": entry["realm"],
                        "mode": entry["mode"],
                        "beat": beat.beat_id,
                        "kind": beat.kind,
                        "has_think": has_think,
                        "valid": len(errs) == 0,
                        "errors": errs,
                    }
                )
            print(f"  done {entry['file']} (running valid: {passed}/{total})", flush=True)

        summary = {
            "model": str(args.model),
            "cards": len(eval_entries),
            "turns": total,
            "first_pass_valid": passed,
            "first_pass_rate": round(passed / max(1, total), 4),
            "think_rate": round(think_count / max(1, total), 4),
            "nonempty_appraisal_rate": round(nonempty_app / max(1, total), 4),
            "silent_timer_clean": f"{timer_clean}/{timer_total}",
            "top_errors": err_counter.most_common(10),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "details": details}, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
