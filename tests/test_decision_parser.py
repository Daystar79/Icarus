import unittest

from icarus.decision import (
    build_messages,
    compact_request,
    extract_event_id,
    extract_identity_anchor,
    extract_recent_replies,
    parse_decision,
)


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

    def test_accepts_simulacra_extended_decision_keys(self):
        raw = (
            '{"id":"evt_06","action":"Rests.","dream":{"scene":"Rain on glass."},'
            '"notebook":{"op":"add","title":"Routes","text":"Avoid the north pier."},'
            '"remember":{"summary":"Avoid the north pier after dusk.","cues":["north pier"]},'
            '"dialect":"clipped coastal cadence"}'
        )
        decision, _, issues = parse_decision(raw, expected_event_id="evt_06")
        self.assertEqual(issues, [])
        self.assertIsNotNone(decision)
        self.assertEqual(decision["dream"]["scene"], "Rain on glass.")
        self.assertEqual(decision["remember"]["summary"], "Avoid the north pier after dusk.")

    def test_rejects_invalid_remember_payloads(self):
        bad_str = '{"id":"evt_06b","remember":"north pier"}'
        decision, _, issues = parse_decision(bad_str, expected_event_id="evt_06b")
        self.assertIsNone(decision)
        self.assertTrue(any("remember must be a memory object" in i for i in issues))

        bad_fields = '{"id":"evt_06c","remember":{"id":"dream:bad","kind":"bogus","summary":"","cues":[]}}'
        decision2, _, issues2 = parse_decision(bad_fields, expected_event_id="evt_06c")
        self.assertIsNone(decision2)
        self.assertTrue(any("dream:" in i for i in issues2))
        self.assertTrue(any("remember.kind" in i for i in issues2))
        self.assertTrue(any("remember.summary" in i for i in issues2))
        self.assertTrue(any("remember.cues" in i for i in issues2))

    def test_rejects_misplaced_and_extra_think_tags(self):
        misplaced = '{"id":"evt_07","action":"Waits."} [THINK]late[/THINK]'
        decision, _, issues = parse_decision(misplaced, expected_event_id="evt_07")
        self.assertIsNone(decision)
        self.assertTrue(any("start of the turn" in i for i in issues))

        extra = '[THINK]ok[/THINK] {"id":"evt_07","action":"[THINK]bad[/THINK]"}'
        decision2, _, issues2 = parse_decision(extra, expected_event_id="evt_07")
        self.assertIsNone(decision2)
        self.assertTrue(any("Extra [THINK]" in i for i in issues2))

        unclosed = '[THINK]never closed {"id":"evt_07"}'
        decision3, _, issues3 = parse_decision(unclosed, expected_event_id="evt_07")
        self.assertIsNone(decision3)
        self.assertTrue(any("Unclosed [THINK]" in i for i in issues3))

    def test_rejects_forbidden_control_tokens(self):
        for tok in ("<think>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "<s>", "</s>"):
            raw = f'{{"id":"evt_08","reply":"Hello {tok} there."}}'
            decision, _, issues = parse_decision(raw, expected_event_id="evt_08")
            self.assertIsNone(decision, f"Expected failure for {tok}")
            self.assertTrue(any(tok in i for i in issues))

    def test_rejects_food_intake_on_activity_start_and_allows_on_complete(self):
        bad_start = (
            '{"id":"evt_09","activity":{"op":"start","kind":"meal"},'
            '"experience":{"stimulus":{"food_intake":30}}}'
        )
        decision, _, issues = parse_decision(bad_start, expected_event_id="evt_09")
        self.assertIsNone(decision)
        self.assertTrue(any("food_intake" in i for i in issues))

        good_complete = (
            '{"id":"evt_09","activity":{"op":"complete","kind":"meal"},'
            '"experience":{"stimulus":{"food_intake":30}}}'
        )
        decision2, _, issues2 = parse_decision(good_complete, expected_event_id="evt_09")
        self.assertEqual(issues2, [])
        self.assertIsNotNone(decision2)

    def test_rejects_bool_appraisal_and_duplicate_appraisal(self):
        raw_bool = '{"id":"evt_10","appraisal":{"unease":true}}'
        decision, _, issues = parse_decision(raw_bool, expected_event_id="evt_10")
        self.assertIsNone(decision)
        self.assertTrue(any("out of range" in i for i in issues))

        raw_dup = '{"id":"evt_10","appraisal":{"unease":20},"experience":{"appraisal":{"unease":20}}}'
        decision2, _, issues2 = parse_decision(raw_dup, expected_event_id="evt_10")
        self.assertIsNone(decision2)
        self.assertTrue(any("Supply appraisal once" in i for i in issues2))

    def test_validates_types_for_text_plans_and_learning(self):
        raw = (
            '{"id":"evt_11","action":123,"outcome":["bad"],"reply":false,'
            '"plans":["not_a_dict"],'
            '"learning":{"topic":"","observation":"","sources":[1,2]}}'
        )
        decision, _, issues = parse_decision(raw, expected_event_id="evt_11")
        self.assertIsNone(decision)
        self.assertTrue(any("action must be a string" in i for i in issues))
        self.assertTrue(any("outcome must be a string" in i for i in issues))
        self.assertTrue(any("reply must be a string" in i for i in issues))
        self.assertTrue(any("plans must be an array of objects" in i for i in issues))
        self.assertTrue(any("learning.topic" in i for i in issues))
        self.assertTrue(any("learning.observation" in i for i in issues))
        self.assertTrue(any("learning.sources" in i for i in issues))

    def test_rejects_jargon_and_copied_card_words_in_reply(self):
        raw_jargon = '{"id":"evt_12","reply":"My polyvagal state is shifting into Z2 right now."}'
        decision, _, issues = parse_decision(raw_jargon, expected_event_id="evt_12")
        self.assertIsNone(decision)
        self.assertTrue(any("Jargon leak" in i for i in issues))

        anchor = {
            "voice": {
                "baseline": "Speaks in clipped coastal cadences whenever harbor fog rolls past the seawall."
            }
        }
        raw_copy = (
            '{"id":"evt_13","reply":"She speaks in clipped coastal cadences whenever harbor fog rolls past the seawall."}'
        )
        decision2, _, issues2 = parse_decision(
            raw_copy, expected_event_id="evt_13", identity_anchor=anchor
        )
        self.assertIsNone(decision2)
        self.assertTrue(any("copies 8+ consecutive words" in i for i in issues2))

    def test_extract_event_id_and_identity_anchor_for_both_payload_shapes(self):
        standard = {
            "event": {"id": "evt_std"},
            "identity_anchor": {"name": "Talia"},
        }
        self.assertEqual(extract_event_id(standard), "evt_std")
        self.assertEqual(extract_identity_anchor(standard), {"name": "Talia"})

        split = {
            "static_prefix": {"identity_anchor": {"name": "Selene"}},
            "dynamic_turn": {"event": {"id": "evt_split"}},
        }
        self.assertEqual(extract_event_id(split), "evt_split")
        self.assertEqual(extract_identity_anchor(split), {"name": "Selene"})

    def test_rejects_repeated_phrase_from_recent_replies(self):
        payload = {
            "event": {"id": "evt_14"},
            "recent": [
                {"id": "evt_12", "reply": "Yes. I am here. You can stay close if you want; I will hear you."},
            ],
        }
        recent = extract_recent_replies(payload)
        self.assertEqual(len(recent), 1)

        repeated = '{"id":"evt_14","reply":"The room is quiet. You can stay close if you want; I will hear you."}'
        decision, _, issues = parse_decision(
            repeated, expected_event_id="evt_14", recent_replies=recent
        )
        self.assertIsNone(decision)
        self.assertTrue(any("repeats phrase" in i for i in issues))

        short_overlap = '{"id":"evt_14","reply":"She lets the breath settle and looks out the window."}'
        decision_short, _, issues_short = parse_decision(
            short_overlap, expected_event_id="evt_14", recent_replies=recent
        )
        self.assertEqual(issues_short, [])
        self.assertIsNotNone(decision_short)

        fresh = '{"id":"evt_14","reply":"The kettle is still warm on the stove."}'
        decision2, _, issues2 = parse_decision(
            fresh, expected_event_id="evt_14", recent_replies=recent
        )
        self.assertEqual(issues2, [])
        self.assertIsNotNone(decision2)

    def test_accepts_motivation_events_and_validates_goal_event_objects(self):
        good = (
            '{"id":"evt_15","goal_events":{"keep_watch":{"choice":"pursued","evidence":"stayed awake"}},'
            '"motivation_events":{"duty":{"strength":80,"evidence":"held the line"}}}'
        )
        decision, _, issues = parse_decision(good, expected_event_id="evt_15")
        self.assertEqual(issues, [])
        self.assertIsNotNone(decision)

        bad = '{"id":"evt_15","goal_events":["wrong"],"motivation_events":["also_wrong"]}'
        decision_bad, _, issues_bad = parse_decision(bad, expected_event_id="evt_15")
        self.assertIsNone(decision_bad)
        self.assertTrue(any("goal_events must be an object" in i for i in issues_bad))
        self.assertTrue(any("motivation_events must be an object" in i for i in issues_bad))

        evidence_only = (
            '{"id":"evt_15","goal_events":{"keep_watch":{"evidence":"stayed awake"}},'
            '"motivation_events":{"duty":{"evidence":"held the line"}}}'
        )
        d_ev, _, i_ev = parse_decision(evidence_only, expected_event_id="evt_15")
        self.assertIsNone(d_ev)
        self.assertTrue(any("requires 'choice' or a goal amendment" in i for i in i_ev))
        self.assertTrue(any("requires at least one change field" in i for i in i_ev))

        new_mot_no_reason = '{"id":"evt_15","motivation_events":{"brand_new":{"strength":60,"evidence":"felt it"}}}'
        payload_with_mots = {"motivations": {"duty": {"reason": "oath", "strength": 70}}}
        d_new, _, i_new = parse_decision(
            new_mot_no_reason, expected_event_id="evt_15", request_payload=payload_with_mots
        )
        self.assertIsNone(d_new)
        self.assertTrue(any("new motivation and requires a non-empty 'reason'" in i for i in i_new))

        empty_reason = '{"id":"evt_15","motivation_events":{"duty":{"reason":"   ","evidence":"felt it"}}}'
        d_empty, _, i_empty = parse_decision(empty_reason, expected_event_id="evt_15")
        self.assertIsNone(d_empty)
        self.assertTrue(any("reason must be a non-empty string" in i for i in i_empty))

        bad_plan = '{"id":"evt_15","plans":[{"context":"eat dinner"}]}'
        d_plan, _, i_plan = parse_decision(bad_plan, expected_event_id="evt_15")
        self.assertIsNone(d_plan)
        self.assertTrue(any("plans[0].id" in i for i in i_plan))
        self.assertTrue(any("plans[0].at" in i for i in i_plan))

        past_plan = '{"id":"evt_15","plans":[{"id":"plan_1","at":"2024-01-01T00:00:00Z","context":"dinner"}]}'
        d_past, _, i_past = parse_decision(
            past_plan,
            expected_event_id="evt_15",
            request_payload={"dynamic_turn": {"at": "2026-12-01T03:30:00+00:00"}},
        )
        self.assertIsNone(d_past)
        self.assertTrue(any("cannot be earlier than current time" in i for i in i_past))

        empty_learning = '{"id":"evt_15","reply":"All quiet.","learning":{}}'
        d_learn, _, i_learn = parse_decision(empty_learning, expected_event_id="evt_15")
        self.assertEqual(i_learn, [])
        self.assertNotIn("learning", d_learn)

    def test_character_consistency_guard_mirrors_golem_loop(self):
        reactive_payload = {
            "static_prefix": {"identity_anchor": {"name": "Talia"}},
            "dynamic_turn": {
                "event": {"id": "evt_16", "kind": "incoming"},
                "body": {"activity": "awake", "stress": 45},
                "emotions": {"sadness": 80},
            },
        }
        concede = '{"id":"evt_16","reply":"Fair enough, I see your point."}'
        d1, _, i1 = parse_decision(concede, expected_event_id="evt_16", request_payload=reactive_payload)
        self.assertIsNone(d1)
        self.assertTrue(any("reactive_anti_concession" in i for i in i1))

        contradict = '{"id":"evt_16","reply":"I am overjoyed! What a great day."}'
        d2, _, i2 = parse_decision(contradict, expected_event_id="evt_16", request_payload=reactive_payload)
        self.assertIsNone(d2)
        self.assertTrue(any("emotion_contradiction" in i for i in i2))

        jargon = '{"id":"evt_16","reply":"My psychosomatic salience is off."}'
        d3, _, i3 = parse_decision(jargon, expected_event_id="evt_16", request_payload=reactive_payload)
        self.assertIsNone(d3)
        self.assertTrue(any("Jargon leak" in i for i in i3))

        ok = '{"id":"evt_16","reply":"Leave it alone. I am not talking about this."}'
        d4, _, i4 = parse_decision(ok, expected_event_id="evt_16", request_payload=reactive_payload)
        self.assertEqual(i4, [])
        self.assertIsNotNone(d4)


if __name__ == "__main__":
    unittest.main()
