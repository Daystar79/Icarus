import unittest

from icarus.decision import build_messages, compact_request, parse_decision


class TestDecisionParsing(unittest.TestCase):
    def test_parses_think_and_raw_json(self):
        raw = (
            "[THINK]Hold the boundary; do not disclose the depot.[/THINK]\n"
            '{"id":"evt_01","action":"Declines to answer.","appraisal":{"unease":40},"reply":"Not tonight."}'
        )
        decision, think, issues = parse_decision(raw, expected_event_id="evt_01")
        self.assertEqual(issues, [])
        self.assertEqual(think, "Hold the boundary; do not disclose the depot.")
        self.assertIsNotNone(decision)
        self.assertEqual(decision["id"], "evt_01")
        self.assertEqual(decision["reply"], "Not tonight.")

    def test_parses_fenced_json_and_inline_think(self):
        raw = '```json\n{"id":"evt_02","_think":"quiet beat","action":"Waits."}\n```'
        decision, think, issues = parse_decision(raw, expected_event_id="evt_02", character_id="talia")
        self.assertEqual(issues, [])
        self.assertEqual(think, "quiet beat")
        self.assertEqual(decision["character_id"], "talia")
        self.assertNotIn("_think", decision)

    def test_rejects_mismatched_event_id_and_bad_appraisal(self):
        raw = '{"id":"wrong","appraisal":{"unease":150,"made_up":10}}'
        decision, _, issues = parse_decision(raw, expected_event_id="evt_03")
        self.assertIsNone(decision)
        self.assertGreaterEqual(len(issues), 3)

    def test_compact_request_strips_static_guidance(self):
        req = {
            "event": {"id": "evt_04", "kind": "incoming", "context": "Hello"},
            "reply_guidance": {"disclosure": "keep private"},
            "behavior_guidance": {
                "enforcement_rules": ["rule1"],
                "recent_action_pattern": ["waited"],
            },
        }
        compacted = compact_request(req)
        self.assertNotIn("reply_guidance", compacted)
        self.assertNotIn("enforcement_rules", compacted["behavior_guidance"])
        self.assertEqual(compacted["behavior_guidance"]["recent_action_pattern"], ["waited"])

    def test_build_messages_supports_split_cache(self):
        payload = {
            "prefix_hash": "abc123",
            "static_prefix": {"identity_anchor": {"name": "Talia"}},
            "dynamic_turn": {"event": {"id": "evt_05", "kind": "idle", "context": ""}},
        }
        msgs = build_messages(payload, compact=True)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("Talia", msgs[0]["content"])
        self.assertEqual(msgs[1]["role"], "user")
        self.assertIn("evt_05", msgs[1]["content"])


if __name__ == "__main__":
    unittest.main()
