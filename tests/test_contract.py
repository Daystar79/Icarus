"""Unit tests for dynamic Simulacra contract validation and tokenization masking."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))

from contract import split_think_and_json, turn_schema, validate_decision  # noqa: E402
from train_lora import format_and_tokenize  # noqa: E402


class _FakeTokenizer:
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [10 + (ord(ch) % 200) for ch in text]


class ContractParityTests(unittest.TestCase):
    def _incoming_request(self) -> dict:
        return {"event": {"id": "evt_001", "text": "Hey there."}}

    def _timer_request(self) -> dict:
        return {"event": {"id": "evt_002", "trigger": "behavior_timer"}}

    def test_turn_schema_requires_four_body_check_fields(self) -> None:
        schema = turn_schema(self._incoming_request())
        bc_required = set(schema["properties"]["body_check"]["required"])
        self.assertEqual(bc_required, {"ate", "slept", "sensation", "peaked"})

    def test_valid_incoming_decision_with_think(self) -> None:
        payload = {
            "id": "evt_001",
            "body_check": {"ate": False, "slept": False, "sensation": "none", "peaked": False},
            "appraisal": {"interest": 65},
            "presentation": {"does": "looks up", "emotion": "warm", "tell": "softens shoulders", "says": "Hey!"},
        }
        text = f"[THINK]Friendly greeting, stay grounded.[/THINK]\n{json.dumps(payload)}"
        think, body = split_think_and_json(text)
        self.assertEqual(think, "Friendly greeting, stay grounded.")
        self.assertTrue(body.startswith("{"))
        self.assertEqual(validate_decision(self._incoming_request(), text, require_nonempty_appraisal=True), [])

    def test_rejects_legacy_feels_and_empty_appraisal(self) -> None:
        payload = {
            "id": "evt_001",
            "body_check": {"ate": False, "slept": False, "sensation": "none", "peaked": False},
            "appraisal": {},
            "presentation": {"feels": "calm", "says": "Hi"},
        }
        errs = validate_decision(self._incoming_request(), json.dumps(payload), require_nonempty_appraisal=True)
        self.assertTrue(any("feels" in e for e in errs))
        self.assertTrue(any("appraisal" in e for e in errs))

    def test_rejects_felt_without_stimulus_and_timer_says(self) -> None:
        payload = {
            "id": "evt_002",
            "body_check": {"ate": False, "slept": False, "sensation": "felt", "peaked": False},
            "presentation": {"says": "Talking to myself"},
        }
        errs = validate_decision(self._timer_request(), json.dumps(payload))
        self.assertTrue(any("sensation='felt'" in e for e in errs))
        self.assertTrue(any("presentation.says" in e for e in errs))

    def test_rejects_forbidden_tokens(self) -> None:
        errs = validate_decision(self._incoming_request(), "<think>nope</think>{}")
        self.assertTrue(any("Forbidden token" in e for e in errs))


class MaskingTests(unittest.TestCase):
    def test_assistant_only_loss_masking(self) -> None:
        tok = _FakeTokenizer()
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
            {"role": "assistant", "content": "ok"},
        ]
        out = format_and_tokenize(msgs, tok, max_seq_len=256)
        # Only "ok" (2 tokens) + eos (1 token) should be unmasked
        unmasked = [lbl for lbl in out["labels"] if lbl != -100]
        self.assertEqual(len(unmasked), 3)
        self.assertEqual(unmasked[-1], tok.eos_token_id)

    def test_middle_out_truncation_keeps_tail_and_head(self) -> None:
        tok = _FakeTokenizer()
        msgs = [
            {"role": "system", "content": "S" * 40},
            {"role": "user", "content": "U" * 200},
            {"role": "assistant", "content": "A" * 20},
        ]
        out = format_and_tokenize(msgs, tok, max_seq_len=80, head_keep=20)
        self.assertEqual(len(out["input_ids"]), 80)
        self.assertEqual(len(out["labels"]), 80)
        # Assistant tail tokens must remain unmasked
        self.assertTrue(any(lbl != -100 for lbl in out["labels"][-21:]))


if __name__ == "__main__":
    unittest.main()
