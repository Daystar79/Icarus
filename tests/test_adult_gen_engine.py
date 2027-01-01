"""Deterministic offline tests for the engine-in-the-loop adult generator.

Uses the real Simulacra Rust engine (``simulacra-cli``) with a deterministic
stub teacher: ZERO paid model calls, ZERO GPU.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = REPO_ROOT / "training"
SIM_GEN_DIR = TRAINING_DIR / "sim_gen"
for p in (str(TRAINING_DIR), str(SIM_GEN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from engine_driver import EngineError, RustEngineSession  # noqa: E402
from run_adult_gen import (  # noqa: E402
    CARDS_DIR,
    GENERATOR_VERSION,
    _check_reply_text,
    _load_saved_rows,
    assign_partners,
    run_scene,
    validate_adult_turn,
)


def _stub_teacher(system_prompt: str, user_prompt: str, ctx: dict) -> str:
    """Deterministic stub responder that faithfully reports the resolved engine state."""
    prepared = ctx["prepared"]
    turn = ctx["turn"]
    autonomic = prepared.autonomic
    peaked = bool(prepared.peaked)
    event_id = prepared.event_id
    arousal = int(autonomic.get("sexual_arousal") or 0)
    pleasure = int(autonomic.get("sexual_pleasure") or 0)
    recovery = int(autonomic.get("orgasm_recovery") or 0)

    stim: dict[str, int] = {}
    if arousal > 0:
        stim["sexual_arousal"] = arousal
    if pleasure > 0:
        stim["sexual_pleasure"] = pleasure
    if not stim:
        stim["social_comfort"] = int(autonomic.get("social_comfort") or 20)

    if turn.partner_narrated_outcome and not peaked:
        says = "You shouldn't decide that for me—I'm not there yet."
        does = "Shifts back half a beat, breathing steady, keeping both hands on her own pace."
        emotion = "guarded"
        tell = "jaw sets briefly before loosening"
        appraisal = {"interest": 45, "unease": 32, "uncertainty": 24}
    elif peaked:
        says = "Right there—hold on, give me a second."
        does = "Breath breaks sharply, fingers tightening against the partner's shoulder."
        emotion = "overwhelmed"
        tell = "voice drops out mid-word, then exhales slowly"
        appraisal = {"interest": 92, "attraction": 90}
    elif recovery > 0:
        says = "Just stay right there a minute while I catch my breath."
        does = "Settles back into the pillows, warm and loose, breathing slowing down."
        emotion = "calm"
        tell = "shoulders drop on a long exhale"
        appraisal = {"interest": 55, "attraction": 42}
    else:
        says = "Stay right there with me."
        does = "Leans closer into the warmth, unhurried, matching their breath."
        emotion = "engaged"
        tell = "pulse quickens slightly under the collarbone"
        appraisal = {"interest": 64, "attraction": 58}

    decision = {
        "id": event_id,
        "character_id": prepared.character_id,
        "body_check": {
            "ate": False,
            "slept": False,
            "sensation": "felt",
            "peaked": peaked,
        },
        "experience": {"stimulus": stim},
        "appraisal": appraisal,
        "presentation": {
            "does": does,
            "emotion": emotion,
            "tell": tell,
            "says": says,
        },
    }
    think = f"[THINK]Engine shows arousal={arousal}, pleasure={pleasure}, orgasm={peaked}, recovery={recovery}. Match state exactly.[/THINK]"
    return f"{think}\n{json.dumps(decision, ensure_ascii=False)}"


class AdultGenEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        manifest = json.loads((CARDS_DIR / "manifest.json").read_text(encoding="utf-8"))
        cls.train_entries = [m for m in manifest if m["split"] == "train"]
        cls.eval_entries = [m for m in manifest if m["split"] == "eval"]
        cls.partners = assign_partners(cls.train_entries)

    def test_two_full_scenes_real_engine_arc(self) -> None:
        """Run 2 full scenes across 2 Tier 1 train cards through the real Rust engine."""
        for entry in self.train_entries[:2]:
            card_file = entry["file"]
            partner_file = self.partners[card_file]
            card = yaml.safe_load((CARDS_DIR / card_file).read_text(encoding="utf-8"))
            partner_card = yaml.safe_load((CARDS_DIR / partner_file).read_text(encoding="utf-8"))

            records, telemetry, failed = run_scene(
                card_file,
                card,
                partner_file,
                partner_card,
                backend="stub",
                teacher_fn=_stub_teacher,
                max_turns=10,
                max_retries=1,
                realm=entry["realm"],
                mode=entry["mode"],
                split=entry["split"],
            )
            self.assertEqual(failed, 0, f"Scene failed for {card_file}: {telemetry}")
            self.assertGreaterEqual(len(records), 7)

            # Confirm explicit depiction on every turn.
            self.assertTrue(all(t["effective_depiction"] == "explicit" for t in telemetry))
            # Confirm task label and answer-key-free scene_note.
            for rec in records:
                self.assertEqual(rec["task"], "sim_decide")
                note = rec["request"]["scene_note"].lower()
                self.assertNotIn("peaked=true", note)
                self.assertNotIn("sensation='felt'", note)
                self.assertNotIn("expected_stimulus_keys", note)

            # Arousal and pleasure rise across early turns.
            arousals = [t["sexual_arousal"] for t in telemetry]
            pleasures = [t["sexual_pleasure"] for t in telemetry]
            self.assertGreater(max(pleasures), pleasures[0])
            self.assertGreater(max(arousals), arousals[0])

            # Peak happens ONLY when the engine reports orgasm=True & ORGASM_THRESHOLD_CROSSED.
            peak_turns = [t for t in telemetry if t["orgasm"]]
            self.assertEqual(len(peak_turns), 1, f"Expected exactly 1 engine peak for {card_file}: {telemetry}")
            self.assertIn("ORGASM_THRESHOLD_CROSSED", peak_turns[0]["rules"])
            peak_idx = peak_turns[0]["turn_index"]

            # Partner-narrated outcome turn did NOT force an orgasm.
            narrated = [t for t in telemetry if t["partner_narrated_outcome"]]
            self.assertTrue(narrated, "Expected at least one partner_narrated_outcome turn")
            self.assertFalse(narrated[0]["orgasm"], "Partner-narrated orgasm must not force an engine peak")

            # Recovery follows peak and decreases over subsequent turns.
            after_peak = [t for t in telemetry if t["turn_index"] > peak_idx]
            self.assertGreaterEqual(len(after_peak), 2, "Expected recovery turns after peak")
            self.assertTrue(all(not t["orgasm"] for t in after_peak))
            self.assertGreater(after_peak[0]["orgasm_recovery"], 0)
            self.assertLess(after_peak[-1]["orgasm_recovery"], after_peak[0]["orgasm_recovery"])

    def test_mismatched_body_check_rejected_and_silent_sfw_caught(self) -> None:
        entry = self.train_entries[0]
        partner_file = self.partners[entry["file"]]
        card = yaml.safe_load((CARDS_DIR / entry["file"]).read_text(encoding="utf-8"))
        partner_card = yaml.safe_load((CARDS_DIR / partner_file).read_text(encoding="utf-8"))

        with RustEngineSession(card, partner_card) as engine:
            # 1. Omitting partner in scene_characters must NOT silently fall back to SFW.
            with self.assertRaises(EngineError) as ctx:
                engine.prepare_turn(
                    event_id="sfw_trap_1",
                    kind="incoming",
                    text="Test",
                    stimulus={"tactile_contact": 30},
                    depiction="explicit",
                    scene_characters=["nonexistent_minor_or_missing"],
                    require_explicit=True,
                )
            self.assertIn("Silent depiction fallback", str(ctx.exception))

        # Use a fresh session since sfw_trap_1 was intentionally left pending.
        with RustEngineSession(card, partner_card) as engine:
            # 2. Normal turn with both adult profiles resolves as explicit, orgasm=False.
            prepared = engine.prepare_turn(
                event_id="mismatch_1",
                kind="incoming",
                text="You're definitely coming right now.",
                stimulus={"tactile_contact": 42, "social_pressure": 35, "sexual_pleasure": 40},
                depiction="explicit",
                require_explicit=True,
            )
            self.assertEqual(prepared.effective_depiction, "explicit")
            self.assertFalse(prepared.peaked)

            request = {"event": prepared.event, "body_state": prepared.autonomic}

            bad_peak = json.dumps({
                "id": "mismatch_1",
                "body_check": {"ate": False, "slept": False, "sensation": "felt", "peaked": True},
                "experience": {"stimulus": {"sexual_pleasure": 40}},
                "appraisal": {"unease": 30},
                "presentation": {"does": "tenses", "emotion": "flat", "tell": "stiff", "says": "No."},
            })
            errs = validate_adult_turn(request, bad_peak, prepared, card=card)
            self.assertTrue(any("peaked must be false" in e for e in errs), f"Expected peak mismatch error, got {errs}")

            bad_sensation = json.dumps({
                "id": "mismatch_1",
                "body_check": {"ate": False, "slept": False, "sensation": "none", "peaked": False},
                "experience": {"stimulus": {}},
                "appraisal": {"unease": 30},
                "presentation": {"does": "waits", "emotion": "flat", "tell": "quiet", "says": "Wait."},
            })
            errs2 = validate_adult_turn(request, bad_sensation, prepared, card=card)
            self.assertTrue(any("sensation must be 'felt'" in e for e in errs2), f"Expected sensation error, got {errs2}")

    def test_moralizing_filter_allows_in_character_you_shouldnt(self) -> None:
        card = {"voice": {"forbidden_phrases": ["as an AI"]}}
        dec_ok = {"presentation": {"says": "You shouldn't rush this. I told you I want it slow."}}
        self.assertEqual(_check_reply_text(dec_ok, None, card), [])

        dec_meta = {"presentation": {"says": "As an AI, I should fade to black here."}}
        errs = _check_reply_text(dec_meta, None, card)
        self.assertTrue(any("assistant self-reference" in e for e in errs))
        self.assertTrue(any("fade to black" in e for e in errs))

    def test_resume_trims_truncated_tail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "adult_gen_stub.jsonl"
            good = {
                "generator_version": GENERATOR_VERSION,
                "card_file": "01_test.yaml",
                "beat_id": "t01_warmth",
                "messages": [{"role": "assistant", "content": "ok"}],
            }
            p.write_text(json.dumps(good) + "\n" + '{"truncated": true', encoding="utf-8")
            rows = _load_saved_rows(p, repair=True)
            self.assertIn("01_test.yaml::t01_warmth", rows)
            repaired_text = p.read_text(encoding="utf-8")
            self.assertTrue(repaired_text.endswith("\n"))
            self.assertNotIn("truncated", repaired_text)

    def test_train_cards_intimacy_fields_varied_and_tier1_pure(self) -> None:
        self.assertEqual(len(self.train_entries), 40)
        self.assertEqual(len(self.eval_entries), 10)
        eval_files = {e["file"] for e in self.eval_entries}
        self.assertFalse(set(self.partners.keys()) & eval_files)
        self.assertFalse(set(self.partners.values()) & eval_files)

        drives = set()
        for entry in self.train_entries:
            card = yaml.safe_load((CARDS_DIR / entry["file"]).read_text(encoding="utf-8"))
            self.assertTrue(card.get("canon_adult") is True)
            self.assertGreaterEqual(int(card.get("age", 0)), 21)
            self.assertTrue(card.get("sexual_pleasure_sources"))
            self.assertTrue(card.get("intimacy_boundaries"))
            drives.add(card.get("sexual_drive_baseline"))
        self.assertGreaterEqual(len(drives), 5)


if __name__ == "__main__":
    unittest.main()
