import sys
import unittest
from pathlib import Path

from icarus.contract import render_golem_decision_gbnf
from icarus.decision import (
    ALLOWED_DECISION_KEYS,
    BODY_STIMULUS_FIELDS,
    REGION_ZONE,
    SYSTEM_TERMS,
    VALID_GOAL_CHOICES,
    VALID_GOAL_FIELDS,
    VALID_GOAL_STATUSES,
    VALID_MOTIVATION_FIELDS,
    VALID_MOTIVATION_STATUSES,
    VALID_PRESSING_NEEDS,
    build_messages,
    check_repeated_reply_opener,
    check_repeated_reply_phrase,
    compact_request,
    extract_event_id,
    extract_identity_anchor,
    extract_recent_replies,
    is_valid_somatic_location,
    parse_decision,
)


def _simulacra_scripts_dir() -> Path:
    return (Path(__file__).resolve().parents[2] / "Simulacra" / "scripts").resolve()


class TestContractParityWithSimulacra(unittest.TestCase):
    def test_allowed_decision_keys_exact_19(self):
        expected = {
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
        self.assertEqual(ALLOWED_DECISION_KEYS, expected)
        self.assertEqual(len(ALLOWED_DECISION_KEYS), 19)

    def test_gbnf_file_matches_contract_generator(self):
        gbnf_path = Path(__file__).resolve().parents[1] / "icarus" / "gbnf" / "golem_decision.gbnf"
        self.assertEqual(gbnf_path.read_text(encoding="utf-8"), render_golem_decision_gbnf())

    def test_parity_with_external_simulacra_modules(self):
        scripts_dir = _simulacra_scripts_dir()
        if not scripts_dir.is_dir():
            self.skipTest(f"External Simulacra checkout not present at {scripts_dir}")

        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import goal_evolution  # type: ignore
        import golem_somatic  # type: ignore
        from golem_loop_modules import lifecycle  # type: ignore

        self.assertEqual(BODY_STIMULUS_FIELDS, frozenset(lifecycle.BODY_STIMULUS_FIELDS))
        self.assertEqual(REGION_ZONE, golem_somatic.REGION_ZONE)
        self.assertEqual(len(REGION_ZONE), 76)
        self.assertEqual(SYSTEM_TERMS, lifecycle.SYSTEM_TERMS)
        self.assertEqual(set(VALID_PRESSING_NEEDS), set(lifecycle.PRESSING_NEED_BANDS.keys()))
        self.assertEqual(set(VALID_GOAL_FIELDS), set(goal_evolution.GOAL_FIELDS))
        self.assertEqual(set(VALID_GOAL_STATUSES), set(goal_evolution.STATUSES))
        self.assertEqual(set(VALID_GOAL_CHOICES), set(goal_evolution.CHOICES))
        self.assertEqual(set(VALID_MOTIVATION_FIELDS), set(goal_evolution.MOTIVATION_FIELDS))
        self.assertEqual(set(VALID_MOTIVATION_STATUSES), set(goal_evolution.MOTIVATION_STATUSES))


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

    def test_strips_explicit_nulls_on_optional_keys(self):
        raw = (
            '{"id":"evt_null","action":"Waits.","reply":"Quiet night.",'
            '"body_check":{"ate":false,"slept":false,"sensation":"none"},'
            '"outcome":null,"appraisal":null,"experience":null,"activity":null,'
            '"goal_events":null,"motivation_events":null,"plans":null,"learning":null,'
            '"remember":null,"dialect":null,"dream":null,"notebook":null,"need_deferral":null}'
        )
        decision, _, issues = parse_decision(
            raw, expected_event_id="evt_null", require_body_check=True
        )
        self.assertEqual(issues, [])
        self.assertIsNotNone(decision)
        self.assertEqual(set(decision.keys()), {"id", "action", "reply", "body_check"})

        null_bc = '{"id":"evt_null2","reply":"Hi.","body_check":null}'
        d2, _, i2 = parse_decision(null_bc, expected_event_id="evt_null2", require_body_check=True)
        self.assertIsNone(d2)
        self.assertTrue(any("missing required body_check" in i for i in i2))

    def test_rejects_mismatched_event_id_and_bad_appraisal(self):
        raw = '{"id":"wrong","appraisal":{"unease":150,"made_up":10}}'
        decision, _, issues = parse_decision(raw, expected_event_id="evt_03")
        self.assertIsNone(decision)
        self.assertGreaterEqual(len(issues), 3)

    def test_compact_request_strips_static_guidance_and_preserves_live_body_signals(self):
        req = {
            "event": {"id": "evt_04", "kind": "incoming", "context": "Hello"},
            "reply_guidance": {"disclosure": "keep private"},
            "body_echo": [{"field": "physical_pleasure", "value": 35, "band": "present"}],
            "pressing_needs": [{"need": "hunger", "level": 68, "band": 0, "cue": "Hunger sits."}],
            "goal_guidance": "Choose how to spend this turn.",
            "expression_guidance": "An ordinary pause can be enough.",
            "behavior_guidance": {
                "enforcement_rules": ["rule1"],
                "identity_first_rule": "rule2",
                "recent_action_pattern": ["waited"],
            },
        }
        compacted = compact_request(req)
        self.assertNotIn("reply_guidance", compacted)
        self.assertNotIn("enforcement_rules", compacted["behavior_guidance"])
        self.assertNotIn("identity_first_rule", compacted["behavior_guidance"])
        self.assertEqual(compacted["behavior_guidance"]["recent_action_pattern"], ["waited"])
        self.assertEqual(compacted["body_echo"], req["body_echo"])
        self.assertEqual(compacted["pressing_needs"], req["pressing_needs"])
        self.assertEqual(compacted["goal_guidance"], req["goal_guidance"])
        self.assertEqual(compacted["expression_guidance"], req["expression_guidance"])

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

    def test_body_check_schema_and_cross_checks(self):
        # Missing when required
        d, _, issues = parse_decision('{"id":"bc_1","reply":"Hi."}', "bc_1", require_body_check=True)
        self.assertIsNone(d)
        self.assertTrue(any("missing required body_check" in i for i in issues))

        # Wrong keys / non-bool / bad sensation
        d_keys, _, i_keys = parse_decision(
            '{"id":"bc_2","body_check":{"ate":false,"slept":false}}', "bc_2", require_body_check=True
        )
        self.assertIsNone(d_keys)
        self.assertTrue(any("exact keys" in i for i in i_keys))

        d_types, _, i_types = parse_decision(
            '{"id":"bc_3","body_check":{"ate":0,"slept":"no","sensation":"maybe"}}',
            "bc_3",
            require_body_check=True,
        )
        self.assertIsNone(d_types)
        self.assertTrue(any("booleans" in i for i in i_types))
        self.assertTrue(any('"none" or "felt"' in i for i in i_types))

        # food_intake vs ate=False
        d_food_bad, _, i_food_bad = parse_decision(
            '{"id":"bc_4","experience":{"stimulus":{"food_intake":45}},"body_check":{"ate":false,"slept":false,"sensation":"felt"}}',
            "bc_4",
            require_body_check=True,
        )
        self.assertIsNone(d_food_bad)
        self.assertTrue(any("body_check.ate is false while food_intake" in i for i in i_food_bad))

        d_food_ok, _, i_food_ok = parse_decision(
            '{"id":"bc_4b","experience":{"stimulus":{"food_intake":45}},"body_check":{"ate":true,"slept":false,"sensation":"felt"}}',
            "bc_4b",
            require_body_check=True,
        )
        self.assertEqual(i_food_ok, [])
        self.assertIsNotNone(d_food_ok)

        # slept=True without sleeping activity
        d_sleep_bad, _, i_sleep_bad = parse_decision(
            '{"id":"bc_5","body_check":{"ate":false,"slept":true,"sensation":"none"}}',
            "bc_5",
            require_body_check=True,
        )
        self.assertIsNone(d_sleep_bad)
        self.assertTrue(any("body_check.slept is true without a sleeping activity" in i for i in i_sleep_bad))

        # slept=True with sleeping activity or sleeping split_cache request
        d_sleep_ok1, _, i_sleep_ok1 = parse_decision(
            '{"id":"bc_5b","activity":{"op":"start","id":"nap_1","kind":"sleep","state":"sleeping","duration_seconds":1800},"body_check":{"ate":false,"slept":true,"sensation":"none"}}',
            "bc_5b",
            require_body_check=True,
        )
        self.assertEqual(i_sleep_ok1, [])
        self.assertIsNotNone(d_sleep_ok1)

        d_sleep_ok2, _, i_sleep_ok2 = parse_decision(
            '{"id":"bc_5c","body_check":{"ate":false,"slept":true,"sensation":"none"}}',
            "bc_5c",
            request_payload={"dynamic_turn": {"body": {"activity": "sleeping"}}},
            require_body_check=True,
        )
        self.assertEqual(i_sleep_ok2, [])
        self.assertIsNotNone(d_sleep_ok2)

        # sensation="felt" without bodily stimulus field
        d_sens_bad, _, i_sens_bad = parse_decision(
            '{"id":"bc_6","body_check":{"ate":false,"slept":false,"sensation":"felt"}}',
            "bc_6",
            require_body_check=True,
        )
        self.assertIsNone(d_sens_bad)
        self.assertTrue(any('body_check.sensation is "felt" without a bodily field' in i for i in i_sens_bad))

        # sensation="felt" with bodily stimulus field
        d_sens_ok, _, i_sens_ok = parse_decision(
            '{"id":"bc_6b","experience":{"stimulus":{"cold_exposure":30}},"body_check":{"ate":false,"slept":false,"sensation":"felt"}}',
            "bc_6b",
            require_body_check=True,
        )
        self.assertEqual(i_sens_ok, [])
        self.assertIsNotNone(d_sens_ok)

    def test_somatic_map_validation_matches_simulacra_regions(self):
        self.assertTrue(is_valid_somatic_location("chest"))
        self.assertTrue(is_valid_somatic_location("left_shoulder"))
        self.assertTrue(is_valid_somatic_location("right_ankle"))
        self.assertTrue(is_valid_somatic_location("skin"))
        self.assertTrue(is_valid_somatic_location("whole_body"))
        self.assertFalse(is_valid_somatic_location("left_skin"))
        self.assertFalse(is_valid_somatic_location("right_whole_body"))
        self.assertFalse(is_valid_somatic_location("wings"))

        good = (
            '{"id":"som_1","body_check":{"ate":false,"slept":false,"sensation":"felt"},'
            '"experience":{"stimulus":{"somatic_map":{'
            '"left_shoulder":{"ache":40},'
            '"skin":{"chill":25},'
            '"whole_body":{"warmth":50},'
            '"pelvic_floor":{"tension":15}'
            "}}}}"
        )
        d_ok, _, i_ok = parse_decision(good, "som_1", require_body_check=True)
        self.assertEqual(i_ok, [])
        self.assertIsNotNone(d_ok)

        bad_region = (
            '{"id":"som_2","body_check":{"ate":false,"slept":false,"sensation":"felt"},'
            '"experience":{"stimulus":{"somatic_map":{"left_skin":{"chill":20},"wings":{"ache":10}}}}}'
        )
        d_bad, _, i_bad = parse_decision(bad_region, "som_2", require_body_check=True)
        self.assertIsNone(d_bad)
        self.assertTrue(any("left_skin" in i for i in i_bad))
        self.assertTrue(any("wings" in i for i in i_bad))

        bad_intensity = (
            '{"id":"som_3","body_check":{"ate":false,"slept":false,"sensation":"felt"},'
            '"experience":{"stimulus":{"somatic_map":{"chest":{"tightness":101,"warmth":true,"":10}}}}}'
        )
        d_int, _, i_int = parse_decision(bad_intensity, "som_3", require_body_check=True)
        self.assertIsNone(d_int)
        self.assertTrue(any("101" in i for i in i_int))
        self.assertTrue(any("True" in i for i in i_int))
        self.assertTrue(any("empty sensation name" in i for i in i_int))

    def test_need_deferral_validation(self):
        good_single = (
            '{"id":"nd_1","body_check":{"ate":false,"slept":false,"sensation":"none"},'
            '"need_deferral":{"need":"hunger","reason":"Finishing the watch first."}}'
        )
        d1, _, i1 = parse_decision(good_single, "nd_1", require_body_check=True)
        self.assertEqual(i1, [])
        self.assertIsNotNone(d1)

        good_list = (
            '{"id":"nd_2","body_check":{"ate":false,"slept":false,"sensation":"none"},'
            '"need_deferral":[{"need":"sleep_debt","reason":"Waiting for the ferry."},'
            '{"need":"fatigue","reason":"Almost home."}]}'
        )
        d2, _, i2 = parse_decision(good_list, "nd_2", require_body_check=True)
        self.assertEqual(i2, [])
        self.assertIsNotNone(d2)

        bad = (
            '{"id":"nd_3","body_check":{"ate":false,"slept":false,"sensation":"none"},'
            '"need_deferral":{"need":"boredom","reason":"   "}}'
        )
        d3, _, i3 = parse_decision(bad, "nd_3", require_body_check=True)
        self.assertIsNone(d3)
        self.assertTrue(any("need_deferral[0].need" in i for i in i3))
        self.assertTrue(any("need_deferral[0].reason" in i for i in i3))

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

    def test_rejects_repeated_phrase_and_opener_from_recent_replies(self):
        payload = {
            "event": {"id": "evt_14"},
            "recent": [
                {"id": "evt_11", "reply": "*She exhales slowly.* Stay if you want."},
                {"id": "evt_12", "reply": "*She exhales slowly.* You can stay close if you want; I will hear you."},
            ],
        }
        recent = extract_recent_replies(payload)
        self.assertEqual(len(recent), 2)
        self.assertIsNotNone(
            check_repeated_reply_phrase(recent, "The room is quiet. You can stay close if you want; I will hear you.")
        )
        self.assertEqual(
            check_repeated_reply_opener(recent, "*She exhales slowly.* Another turn."),
            "*She exhales slowly.*",
        )

        repeated = '{"id":"evt_14","reply":"*She exhales slowly.* You can stay close if you want; I will hear you."}'
        decision, _, issues = parse_decision(
            repeated, expected_event_id="evt_14", recent_replies=recent
        )
        self.assertIsNone(decision)
        self.assertTrue(any("repeats phrase" in i for i in issues))
        self.assertTrue(any("repeats opener" in i for i in issues))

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

        constrained_payload = {
            "static_prefix": {"identity_anchor": {"name": "Talia"}},
            "dynamic_turn": {
                "event": {"id": "evt_17", "kind": "incoming"},
                "body": {
                    "activity": "awake",
                    "cognitive_regime": "constrained_deliberative",
                    "pressure_band": "constrained",
                },
            },
        }
        d5, _, i5 = parse_decision(
            '{"id":"evt_17","reply":"You\'re right, I concede."}',
            expected_event_id="evt_17",
            request_payload=constrained_payload,
        )
        self.assertIsNone(d5)
        self.assertTrue(any("reactive_anti_concession" in i for i in i5))

        d6, _, i6 = parse_decision(
            '{"id":"evt_17","reply":"I am in the constrained pressure_band right now."}',
            expected_event_id="evt_17",
            request_payload=constrained_payload,
        )
        self.assertIsNone(d6)
        self.assertTrue(any("Jargon leak" in i for i in i6))


if __name__ == "__main__":
    unittest.main()
