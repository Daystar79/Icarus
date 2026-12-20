#!/usr/bin/env python3
"""
prepare_dataset.py — Ingestion, Validation, and Mixing Pipeline for Ministral 3 3B
================================================================================
Validates Simulacra simulation data (`sim_decide` and `sim_render_chat`),
mixes in Stage 0 general conversational replay (to prevent base model collapse),
and produces train/validation splits ready for LoRA / SFT training.
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BANNED_PROSE_JARGON = [
    r"\bpolyvagal\b",
    r"\bZ[1-6]\b",
    r"\bsomatic zone",
    r"\breactive regime\b",
    r"\bdeliberative regime\b",
    r"\bcognitive_regime\b",
    r"\bconstrained_deliberative\b",
    r"\bconstrained deliberative\b",
    r"\bpressure_band\b",
    r"\bpressure band\b",
    r"\bcognitive bias\b",
    r"\barbitration_status\b",
    r"\bbypassed_reactive\b",
    r"\bmask_strain\b",
    r"\bmask strain\b",
    r"\bmask_fracture\b",
    r"\binner split\b",
    r"\bsubconscious_visceral_truth\b",
    r"\bconscious_rationalization\b",
    r"\bpolyvagal_mode\b",
    r"\bDEFENSIVE_ACTIVE\b",
    r"\bGENERATIVE_ACTIVE\b",
    r"\bventral_grounded\b",
    r"\bsympathetic_mobilized\b",
    r"\bdorsal_freeze\b",
    r"\bdissociated_tunnel\b",
    r"\barbitrated\b",
    r"\bautonomic_surge\b",
    r"\binternal_friction\b",
    r"\bsalience\b",
    r"\bsomatic_map\b",
    r"\bpriority_arbitration\b",
    r"\bsensory_tunneling\b",
    r"\bdefense_posture\b",
    r"\brelational_momentum\b",
    r"\bpsychosomatic\b",
    r"\badrenaline\b",
    r"\bdopamine\b",
    r"\bserotonin\b",
    r"\boxytocin\b",
    r"\bvasopressin\b",
    r"\bendorphins\b",
    r"\bmelatonin\b",
    r"\bcortisol\b",
    r"\bendocrine\b",
    r"\bautonomic\b",
    r"\bocular fatigue\b",
    r"\bocular strain\b",
    r"\bsleep debt\b",
    r"\bsocial comfort\b",
    r"\bvisceral comfort\b",
    r"\bplayful stimulation\b",
    r"\bperipheral perfusion\b",
    r"\bpostural bracing\b",
    r"\bregister shift\b",
    r"\benergy expenditure\b",
]

SYSTEM_TERMS = (
    "polyvagal",
    "ventral_grounded",
    "sympathetic_mobilized",
    "dorsal_freeze",
    "dissociated_tunnel",
    "defensive_active",
    "generative_active",
    "bypassed_reactive",
    "arbitrated",
    "mask_fracture",
    "mask_strain",
    "cognitive_regime",
    "constrained_deliberative",
    "pressure_band",
    "autonomic_surge",
    "internal_friction",
    "salience",
    "somatic_map",
    "priority_arbitration",
    "subconscious_visceral_truth",
    "conscious_rationalization",
    "sensory_tunneling",
    "defense_posture",
    "relational_momentum",
    "psychosomatic",
)

CONCESSION_PATTERNS = (
    r"\byou(?:'re| are) right\b",
    r"\bi was wrong\b",
    r"\bfair enough\b",
    r"\bi concede\b",
    r"\byou convinced me\b",
    r"\bi see your point\b",
    r"\bthat makes sense\b",
    r"\bi'?ll do what you (?:say|want)\b",
    r"\bi'?ll go along with (?:it|you|that)\b",
    r"\bi'?ll change my mind\b",
)

EMOTION_ASSERTIONS = {
    "joy": (
        r"\bi(?:'m| am) (?:overjoyed|ecstatic|delighted|thrilled|over the moon)\b",
        r"\bwhat a (?:joy|great day|wonderful surprise)\b",
    ),
    "sadness": (r"\bi(?:'m| am) (?:devastated|heartbroken|crushed|gutted)\b",),
}
OPPOSING_EMOTIONS = {("joy", "sadness"), ("joy", "alarm"), ("joy", "fear")}
REACTIVE_STRESS = 40

FORBIDDEN_CONTROL_TOKENS = [
    "[INST]",
    "[/INST]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "<s>",
    "</s>",
    "<think>",
    "</think>",
]

ALLOWED_DECISION_KEYS = {
    "id",
    "character_id",
    "action",
    "outcome",
    "reply",
    "body_check",
    "appraisal",
    "experience",
    "activity",
    "behavior",
    "goal_events",
    "motivation_events",
    "plans",
    "learning",
    "remember",
    "dialect",
    "dream",
    "notebook",
    "need_deferral",
}

VALID_ACTIVITY_OPS = {"start", "complete", "extend", "interrupt", "resume"}
VALID_APPRAISAL_KEYS = {"interest", "attraction", "disgust", "unease", "uncertainty"}


def split_think_and_body(text: str) -> Tuple[Optional[str], str, List[str]]:
    """Extracts optional leading [THINK]...[/THINK] block and returns (think, body, issues)."""
    issues: List[str] = []
    stripped = text.strip()
    if stripped.startswith("[THINK]"):
        end_idx = stripped.find("[/THINK]")
        if end_idx == -1:
            return None, stripped, ["Unclosed [THINK] block"]
        think = stripped[len("[THINK]") : end_idx].strip()
        body = stripped[end_idx + len("[/THINK]") :].strip()
        if "[THINK]" in body or "[/THINK]" in body:
            issues.append("Extra [THINK] tag outside leading block")
        return think, body, issues
    if "[THINK]" in stripped or "[/THINK]" in stripped:
        issues.append("[THINK] tag must appear only at the start of the turn")
    return None, stripped, issues


def check_text_cleanliness(text: str, label: str) -> List[str]:
    """Checks for leaked engine jargon or forbidden control tokens in prose/reply."""
    issues: List[str] = []
    for tok in FORBIDDEN_CONTROL_TOKENS:
        if tok in text:
            issues.append(f"Forbidden control token {tok} in {label}")
    for pattern in BANNED_PROSE_JARGON:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            issues.append(f"Jargon leak in {label}: '{match.group(0)}'")
    return issues


def check_copied_anchor_words(identity_anchor: Dict[str, Any], reply: str) -> Optional[str]:
    """Mirrors golem_loop.copied_card_field: flag 8+ consecutive words copied from card fields."""
    reply_words = re.findall(r"[a-z0-9']+", reply.lower())
    if len(reply_words) < 8:
        return None
    reply_ngrams = {" ".join(reply_words[i : i + 8]) for i in range(len(reply_words) - 7)}

    candidates: List[Tuple[str, str]] = []
    for key in ("cognitive_bias", "cognitive_gift"):
        val = identity_anchor.get(key)
        if isinstance(val, str):
            candidates.append((key, val))
    voice = identity_anchor.get("voice")
    if isinstance(voice, dict):
        for k, v in voice.items():
            if isinstance(v, str):
                candidates.append((f"voice.{k}", v))

    for field_name, text in candidates:
        words = re.findall(r"[a-z0-9']+", text.lower())
        if len(words) < 8:
            continue
        for i in range(len(words) - 7):
            if " ".join(words[i : i + 8]) in reply_ngrams:
                return field_name
    return None


def check_character_consistency(req: Dict[str, Any], reply: str) -> Optional[str]:
    """Mirrors golem_loop.character_consistency_violation() across decision_context & raw requests."""
    lowered = reply.casefold()
    for term in SYSTEM_TERMS:
        if term in lowered:
            return "off_page_matrix"

    source = req.get("dynamic_turn") if isinstance(req.get("dynamic_turn"), dict) else req
    body: Dict[str, Any] = {}
    emotions: Dict[str, Any] = {}
    tick = source.get("tick")
    if isinstance(tick, dict) and isinstance(tick.get("psychosomatic_snapshot"), dict):
        snap = tick["psychosomatic_snapshot"]
        if isinstance(snap.get("autonomic_state"), dict):
            body = snap["autonomic_state"]
        affect = snap.get("affective_state")
        if isinstance(affect, dict):
            if isinstance(affect.get("emotions"), dict) and affect["emotions"]:
                emotions = affect["emotions"]
            elif isinstance(affect.get("primary_emotion"), str):
                emotions = {affect["primary_emotion"]: affect.get("emotional_intensity", 0)}
    else:
        if isinstance(source.get("body"), dict):
            body = source["body"]
        if isinstance(source.get("emotions"), dict):
            emotions = source["emotions"]

    stress = body.get("stress", 0) or 0
    arousal = body.get("arousal", 0) or 0
    reactive = (
        body.get("cognitive_regime") in ("reactive", "constrained_deliberative")
        or body.get("pressure_band") in ("constrained", "reactive")
        or bool(body.get("autonomic_surge"))
        or (isinstance(stress, (int, float)) and stress >= REACTIVE_STRESS)
        or (isinstance(arousal, (int, float)) and arousal >= REACTIVE_STRESS)
    )
    if reactive:
        for pattern in CONCESSION_PATTERNS:
            if re.search(pattern, lowered):
                return "reactive_anti_concession"

    numeric_emotions = {
        k: v for k, v in emotions.items() if isinstance(k, str) and isinstance(v, (int, float))
    }
    if numeric_emotions:
        dominant, intensity = max(numeric_emotions.items(), key=lambda item: item[1])
        if intensity >= 70 and dominant in EMOTION_ASSERTIONS:
            for other, patterns in EMOTION_ASSERTIONS.items():
                if (dominant, other) in OPPOSING_EMOTIONS or (other, dominant) in OPPOSING_EMOTIONS:
                    for pattern in patterns:
                        if re.search(pattern, lowered):
                            return "emotion_contradiction"
    return None


def try_parse_request(user_content: str) -> Optional[Dict[str, Any]]:
    """Attempts to parse a sim_decide user message as a pending_request JSON object."""
    text = user_content.strip()
    if not text.startswith("{"):
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def validate_sim_decide(messages: List[Dict[str, Any]]) -> List[str]:
    """Validates a sim_decide record against golem_loop.resolve() expectations."""
    assistant_text = messages[-1].get("content", "")
    _think, body, issues = split_think_and_body(assistant_text)
    if issues:
        return issues

    try:
        decision = json.loads(body)
    except json.JSONDecodeError as e:
        return [f"Decision is not valid JSON: {e}"]

    if not isinstance(decision, dict):
        return ["Decision JSON must be an object"]

    event_id = decision.get("id")
    if not isinstance(event_id, str) or not event_id.strip():
        issues.append("Decision missing string 'id'")

    unknown = sorted(set(decision.keys()) - ALLOWED_DECISION_KEYS)
    if unknown:
        issues.append(f"Unexpected decision keys: {', '.join(unknown)}")

    for key in ("action", "outcome"):
        if key in decision and not isinstance(decision[key], str):
            issues.append(f"Decision '{key}' must be a string")

    user_msgs = [m for m in messages if m.get("role") == "user"]
    req = try_parse_request(user_msgs[-1].get("content", "")) if user_msgs else None
    if req and isinstance(req.get("event"), dict):
        req_id = req["event"].get("id")
        if isinstance(req_id, str) and event_id != req_id:
            issues.append(f"Decision id '{event_id}' does not match event.id '{req_id}'")

    if "reply" in decision:
        reply = decision["reply"]
        if not isinstance(reply, str) or not reply.strip():
            issues.append("Decision 'reply' must be a non-empty string when present")
        else:
            issues.extend(check_text_cleanliness(reply, "reply"))
            if req:
                violation = check_character_consistency(req, reply)
                if violation:
                    issues.append(f"Reply violates character consistency ({violation})")
                if isinstance(req.get("identity_anchor"), dict):
                    copied = check_copied_anchor_words(req["identity_anchor"], reply)
                    if copied:
                        issues.append(f"Reply copies 8+ words from {copied}")

    if "goal_events" in decision and not isinstance(decision["goal_events"], dict):
        issues.append("Decision 'goal_events' must be an object keyed by goal ID")

    if "motivation_events" in decision and not isinstance(decision["motivation_events"], dict):
        issues.append("Decision 'motivation_events' must be an object keyed by motivation ID")

    if "appraisal" in decision:
        appraisal = decision["appraisal"]
        if not isinstance(appraisal, dict):
            issues.append("Decision 'appraisal' must be an object")
        else:
            for k, v in appraisal.items():
                if k not in VALID_APPRAISAL_KEYS:
                    issues.append(f"Unknown appraisal key '{k}'")
                elif not isinstance(v, (int, float)) or not 0 <= v <= 100:
                    issues.append(f"Appraisal '{k}' must be 0..100")

    if "activity" in decision:
        act = decision["activity"]
        if not isinstance(act, dict):
            issues.append("Decision 'activity' must be an object")
        else:
            op = act.get("op")
            if op not in VALID_ACTIVITY_OPS:
                issues.append(f"Invalid activity.op '{op}'")
            if op == "start" and isinstance(decision.get("experience"), dict):
                exp = decision["experience"]
                stim = exp.get("stimulus", {}) if isinstance(exp.get("stimulus"), dict) else {}
                if "food_intake" in exp or "food_intake" in stim:
                    issues.append("food_intake cannot be applied on activity.op == 'start'")

    if "plans" in decision:
        plans = decision["plans"]
        if not isinstance(plans, list) or any(not isinstance(p, dict) for p in plans):
            issues.append("Decision 'plans' must be an array of objects")

    if "learning" in decision:
        learning = decision["learning"]
        if not isinstance(learning, dict) or not isinstance(learning.get("topic"), str) or not isinstance(learning.get("observation"), str):
            issues.append("Decision 'learning' requires 'topic' and 'observation' strings")

    return issues


def validate_sim_render_chat(messages: List[Dict[str, Any]]) -> List[str]:
    """Validates an in-character sim_render_chat turn."""
    assistant_text = messages[-1].get("content", "")
    _think, body, issues = split_think_and_body(assistant_text)
    if len(body.strip()) < 2:
        issues.append("Assistant reply is empty")
    issues.extend(check_text_cleanliness(body, "sim_render_chat"))
    return issues


def validate_simulacra_sample(sample: Dict[str, Any]) -> List[str]:
    """Dispatches validation based on task tag or assistant JSON structure."""
    msgs = sample.get("messages", [])
    if not isinstance(msgs, list) or len(msgs) < 2:
        return ["Missing messages array"]
    if msgs[-1].get("role") != "assistant":
        return ["Final message must be assistant"]

    task = sample.get("task")
    if task == "sim_decide":
        return validate_sim_decide(msgs)
    if task == "sim_render_chat":
        return validate_sim_render_chat(msgs)

    # Auto-detect when task metadata is omitted
    _think, body, think_issues = split_think_and_body(msgs[-1].get("content", ""))
    if not think_issues and body.startswith("{"):
        return validate_sim_decide(msgs)
    return validate_sim_render_chat(msgs)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not path.exists():
        return records
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[WARN] Error decoding line {idx} in {path.name}: {e}")
    return records


def download_open_chat_dataset(target_path: Path, max_samples: int = 1500):
    """Downloads multi-turn general chat samples if explicitly requested."""
    print(f"[*] Downloading general chat samples from Hugging Face Hub (target: {max_samples} samples)...")
    try:
        from datasets import load_dataset
        ds = load_dataset("OpenAssistant/oasst2", split="train", streaming=True)
        samples = []
        for row in ds:
            if row.get("lang") != "en":
                continue
            text = row.get("text", "").strip()
            if text:
                samples.append({
                    "messages": [
                        {"role": "user", "content": "Respond clearly and helpfully."},
                        {"role": "assistant", "content": text},
                    ],
                    "type": "general_chat",
                })
                if len(samples) >= max_samples:
                    break
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")
        print(f"[SUCCESS] Saved {len(samples)} general chat samples to: {target_path}")
    except Exception as e:
        print(f"[ERROR] Failed to download general chat dataset: {e}")


def process_and_mix(
    cognitive_dir: Path,
    general_dir: Path,
    output_dir: Path,
    cognitive_ratio: float = 0.75,
    val_split: float = 0.05,
    seed: int = 42,
):
    random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    sim_samples: List[Dict[str, Any]] = []
    seen_paths = set()
    seen_record_keys = set()
    skipped_duplicates = 0
    search_dirs = [cognitive_dir] if cognitive_dir.exists() else [Path("training_data")]
    for d in search_dirs:
        if d.exists():
            jsonl_files = sorted(d.rglob("*.jsonl"))
            non_combined = [p for p in jsonl_files if not p.name.endswith("_combined.jsonl")]
            if non_combined:
                jsonl_files = non_combined
            for p in jsonl_files:
                p_resolved = p.resolve()
                if p_resolved in seen_paths:
                    continue
                seen_paths.add(p_resolved)
                print(f"[*] Reading simulation dataset file: {p}")
                loaded = load_jsonl(p)
                for item in loaded:
                    item.setdefault("type", "simulacra_sim")
                    msgs = item.get("messages")
                    dedupe_key = (
                        json.dumps(msgs, sort_keys=True, ensure_ascii=False)
                        if isinstance(msgs, list)
                        else json.dumps(item, sort_keys=True, ensure_ascii=False)
                    )
                    if dedupe_key in seen_record_keys:
                        skipped_duplicates += 1
                        continue
                    seen_record_keys.add(dedupe_key)
                    sim_samples.append(item)
    if skipped_duplicates:
        print(f"[*] Deduplicated {skipped_duplicates} duplicate Simulacra records.")

    general_samples: List[Dict[str, Any]] = []
    stage0_path = Path("datagen/export/stage0_general_sft.jsonl")
    if stage0_path.exists():
        print(f"[*] Loading Stage 0 general replay from: {stage0_path}")
        for item in load_jsonl(stage0_path):
            item.setdefault("type", "general_chat")
            general_samples.append(item)

    if general_dir.exists():
        for p in sorted(general_dir.glob("*.jsonl")):
            if p.name == "no_robots.jsonl":
                continue
            for item in load_jsonl(p):
                item.setdefault("type", "general_chat")
                general_samples.append(item)

    print(f"[*] Loaded {len(sim_samples)} Simulacra records from {cognitive_dir}")
    print(f"[*] Loaded {len(general_samples)} General Chat replay records")

    valid_sim: List[Dict[str, Any]] = []
    invalid_count = 0
    for idx, sample in enumerate(sim_samples):
        issues = validate_simulacra_sample(sample)
        if issues:
            invalid_count += 1
            if invalid_count <= 10:
                print(f"[VALIDATION FAIL] Sample #{idx}: {', '.join(issues)}")
        else:
            valid_sim.append(sample)

    if sim_samples:
        print(f"[*] Simulacra Validation: {len(valid_sim)} passed, {invalid_count} rejected.")
    else:
        print(f"[!] No Simulacra samples found in {cognitive_dir}/ yet.")

    if valid_sim and general_samples:
        target_total = int(len(valid_sim) / cognitive_ratio)
        target_general_count = target_total - len(valid_sim)
        selected_general = (
            random.sample(general_samples, target_general_count)
            if len(general_samples) > target_general_count
            else general_samples
        )
        combined = valid_sim + selected_general
    elif valid_sim:
        print("[WARN] No general chat replay found! Training base model without replay may harm conversational flow.")
        combined = valid_sim
    else:
        combined = general_samples

    random.shuffle(combined)
    total_count = len(combined)
    if total_count == 0:
        print("[ERROR] No data available to build train/val splits.")
        return

    val_count = max(1, int(total_count * val_split))
    val_data = combined[:val_count]
    train_data = combined[val_count:]

    train_file = output_dir / "train.jsonl"
    val_file = output_dir / "val.jsonl"

    with open(train_file, "w", encoding="utf-8") as f:
        for r in train_data:
            f.write(json.dumps(r) + "\n")

    with open(val_file, "w", encoding="utf-8") as f:
        for r in val_data:
            f.write(json.dumps(r) + "\n")

    print("\n" + "=" * 60)
    print("DATASET PREPARATION SUMMARY:")
    print("=" * 60)
    print(f"Total Combined Records:  {total_count}")
    print(f"  - Simulacra Sim:       {len(valid_sim)}")
    print(f"  - General Replay:      {total_count - len(valid_sim)}")
    print(f"Train Split:             {len(train_data)} records -> {train_file}")
    print(f"Val Split:               {len(val_data)} records -> {val_file}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Ingest, validate, and mix Simulacra/Golem datasets for Ministral 3 3B")
    parser.add_argument("--cognitive-dir", type=Path, default=Path("training_data"), help="Dir containing Simulacra JSONL (default: training_data)")
    parser.add_argument("--general-dir", type=Path, default=Path("data/general_chat"), help="Dir containing optional extra general chat JSONL")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"), help="Output dir for train/val splits")
    parser.add_argument("--cognitive-ratio", type=float, default=0.75, help="Proportion of Simulacra samples (default: 0.75)")
    parser.add_argument("--download-general-chat", action="store_true", help="Download open-source general chat dataset")
    parser.add_argument("--samples", type=int, default=1500, help="Number of general chat samples to download")
    args = parser.parse_args()

    args.cognitive_dir.mkdir(parents=True, exist_ok=True)
    args.general_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.download_general_chat:
        download_open_chat_dataset(args.general_dir / "oasst2_en.jsonl", max_samples=args.samples)

    process_and_mix(
        cognitive_dir=args.cognitive_dir,
        general_dir=args.general_dir,
        output_dir=args.output_dir,
        cognitive_ratio=args.cognitive_ratio,
    )


if __name__ == "__main__":
    main()
