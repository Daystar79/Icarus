import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from icarus.config import IcarusConfig
from icarus.loop_host import (
    format_chat_reply,
    main,
    make_decide_callback,
    run_daemon,
    validate_init_files,
)


class _FakeSLMClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def chat_completion(self, messages, **kwargs):
        self.calls.append((list(messages), dict(kwargs)))
        return self._responses.pop(0)


class TestLoopHost(unittest.TestCase):
    def test_make_decide_callback_retries_and_invokes_on_think(self):
        client = _FakeSLMClient(
            [
                '{"id":"evt_wrong","reply":"My polyvagal state is calm."}',
                '[THINK]Keep it brief [note 1].[/THINK]\n{"id":"evt_42","action":"Nods.","reply":"Fine.","body_check":{"ate":false,"slept":false,"sensation":"none"}}',
            ]
        )
        cfg = IcarusConfig(temperature=0.7, max_retries=2, split_cache=True, use_grammar=True)
        thinks = []
        decide = make_decide_callback(
            client, cfg, character_id="talia", on_think=thinks.append
        )

        payload = {
            "static_prefix": {"identity_anchor": {"name": "Talia"}},
            "dynamic_turn": {"event": {"id": "evt_42", "kind": "incoming", "context": "Ready?"}},
        }
        decision = decide(payload)

        self.assertEqual(decision["id"], "evt_42")
        self.assertEqual(decision["character_id"], "talia")
        self.assertEqual(thinks, ["Keep it brief [note 1]."])
        self.assertEqual(len(client.calls), 2)
        self.assertAlmostEqual(client.calls[0][1]["temperature"], 0.7)
        self.assertAlmostEqual(client.calls[1][1]["temperature"], 0.4)
        self.assertTrue(client.calls[0][1]["stream"])
        self.assertTrue(client.calls[0][1]["cache_prompt"])
        self.assertIsNotNone(client.calls[0][1]["grammar"])
        self.assertIn("failed validation", client.calls[1][0][-1]["content"])

    def test_make_decide_callback_enforces_required_body_check(self):
        client = _FakeSLMClient(
            [
                '{"id":"evt_bc","action":"Nods.","reply":"Sure."}',
                '{"id":"evt_bc","action":"Nods.","reply":"Sure.","body_check":{"ate":false,"slept":false,"sensation":"none"}}',
            ]
        )
        cfg = IcarusConfig(max_retries=1)
        decide = make_decide_callback(client, cfg)
        payload = {"event": {"id": "evt_bc", "kind": "incoming", "context": "Hi"}}
        decision = decide(payload)
        self.assertEqual(decision["body_check"], {"ate": False, "slept": False, "sensation": "none"})
        self.assertEqual(len(client.calls), 2)
        self.assertIn("body_check", client.calls[1][0][-1]["content"])

    def test_make_decide_callback_catches_card_copy_leak_and_exhausts_retries(self):
        anchor = {
            "voice": {
                "baseline": "Speaks in clipped coastal cadences whenever harbor fog rolls past the seawall."
            }
        }
        bad = '{"id":"evt_99","reply":"She speaks in clipped coastal cadences whenever harbor fog rolls past the seawall.","body_check":{"ate":false,"slept":false,"sensation":"none"}}'
        client = _FakeSLMClient([bad, bad])
        cfg = IcarusConfig(max_retries=1)
        decide = make_decide_callback(client, cfg)

        payload = {"identity_anchor": anchor, "event": {"id": "evt_99", "kind": "incoming", "context": "Hi"}}
        with self.assertRaises(RuntimeError) as ctx:
            decide(payload)
        self.assertIn("copies 8+ consecutive words", str(ctx.exception))
        self.assertEqual(len(client.calls), 2)

    def test_repetition_guard_is_opt_in_by_default(self):
        repeated = '{"id":"evt_rep","reply":"Quiet now. You can stay close if you want; I will hear you.","body_check":{"ate":false,"slept":false,"sensation":"none"}}'
        client = _FakeSLMClient([repeated])
        cfg = IcarusConfig(max_retries=2)
        self.assertFalse(cfg.check_repetition)
        decide = make_decide_callback(client, cfg)
        payload = {
            "event": {"id": "evt_rep", "kind": "incoming", "context": "What next?"},
            "recent": [
                {"id": "prev", "reply": "You can stay close if you want; I will hear you."}
            ],
        }
        decision = decide(payload)
        self.assertEqual(len(client.calls), 1)
        self.assertIn("You can stay close", decision["reply"])

    def test_repetition_retry_raises_temperature_and_penalties_when_enabled(self):
        client = _FakeSLMClient(
            [
                '{"id":"evt_rep","reply":"Quiet now. You can stay close if you want; I will hear you.","body_check":{"ate":false,"slept":false,"sensation":"none"}}',
                '{"id":"evt_rep","reply":"I put the mug down by the window.","body_check":{"ate":false,"slept":false,"sensation":"none"}}',
            ]
        )
        cfg = IcarusConfig(
            temperature=0.7,
            frequency_penalty=0.4,
            presence_penalty=0.4,
            max_retries=2,
            check_repetition=True,
        )
        decide = make_decide_callback(client, cfg)
        payload = {
            "event": {"id": "evt_rep", "kind": "incoming", "context": "What next?"},
            "recent": [
                {"id": "prev", "reply": "You can stay close if you want; I will hear you."}
            ],
        }
        decision = decide(payload)
        self.assertEqual(decision["reply"], "I put the mug down by the window.")
        self.assertGreater(client.calls[1][1]["temperature"], client.calls[0][1]["temperature"])
        self.assertGreater(
            client.calls[1][1]["frequency_penalty"], client.calls[0][1]["frequency_penalty"]
        )

    def test_make_decide_callback_retries_on_reactive_anti_concession(self):
        client = _FakeSLMClient(
            [
                '{"id":"evt_stress","reply":"Fair enough, you\'re right.","body_check":{"ate":false,"slept":false,"sensation":"none"}}',
                '{"id":"evt_stress","reply":"Back off. I\'m not agreeing to that.","body_check":{"ate":false,"slept":false,"sensation":"none"}}',
            ]
        )
        cfg = IcarusConfig(temperature=0.7, max_retries=2)
        decide = make_decide_callback(client, cfg)
        payload = {
            "event": {"id": "evt_stress", "kind": "incoming", "context": "Admit it."},
            "body": {"activity": "awake", "stress": 55, "cognitive_regime": "reactive"},
            "emotions": {"alarm": 72},
        }
        decision = decide(payload)
        self.assertEqual(decision["reply"], "Back off. I'm not agreeing to that.")
        self.assertEqual(len(client.calls), 2)
        self.assertIn("reactive_anti_concession", client.calls[1][0][-1]["content"])

    def test_init_preflight_catches_character_id_mismatch_and_malformed_yaml_before_db_creation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db_path = tmp / "runtime.sqlite3"
            card = tmp / "character.yaml"
            log = tmp / "character_log.yaml"

            # Mismatched character_id
            card.write_text("character_id: mara\nname: Mara\n", encoding="utf-8")
            log.write_text("character_id: devon\nmemories: []\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                validate_init_files(card, log)
            self.assertIn("character_id mismatch", str(ctx.exception))

            init_called = []

            class FakeGolemLoop:
                @staticmethod
                def initialize_character(*args, **kwargs):
                    init_called.append((args, kwargs))
                    return {"status": "initialized"}

            with (
                mock.patch("icarus.loop_host.load_golem_loop", return_value=FakeGolemLoop),
                mock.patch("sys.stderr", new_callable=io.StringIO) as err,
            ):
                rc = main(["init", "--db", str(db_path), "--card", str(card), "--log", str(log)])
            self.assertEqual(rc, 1)
            self.assertIn("character_id mismatch", err.getvalue())
            self.assertEqual(init_called, [])
            self.assertFalse(db_path.exists())

            # Malformed YAML
            bad_card = tmp / "bad.yaml"
            bad_card.write_text("character_id: [unclosed\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx2:
                validate_init_files(bad_card)
            self.assertIn("Malformed YAML", str(ctx2.exception))

            # Matching card and log succeeds
            log.write_text("character_id: mara\nmemories: []\n", encoding="utf-8")
            info = validate_init_files(card, log)
            self.assertEqual(info, {"card_character_id": "mara", "log_character_id": "mara"})
            with (
                mock.patch("icarus.loop_host.load_golem_loop", return_value=FakeGolemLoop),
                mock.patch("sys.stdout", new_callable=io.StringIO),
            ):
                rc_ok = main(["init", "--db", str(db_path), "--card", str(card), "--log", str(log)])
            self.assertEqual(rc_ok, 0)
            self.assertEqual(len(init_called), 1)

    def test_cli_wake_does_not_pass_removed_compact_kwarg(self):
        wake_calls = []

        class FakeGolemLoop:
            @staticmethod
            def wake_character(db, decide, *, event=None, split_cache=False, character_id=None):
                wake_calls.append({"event": event, "split_cache": split_cache, "character_id": character_id})
                return {"events": []}

        with (
            mock.patch("icarus.loop_host.load_golem_loop", return_value=FakeGolemLoop),
            mock.patch("sys.stdout", new_callable=io.StringIO),
            mock.patch.dict(os.environ, {"ICARUS_SPLIT_CACHE": "0"}),
        ):
            rc1 = main(["wake", "--db", "/tmp/char.sqlite3"])
        with (
            mock.patch("icarus.loop_host.load_golem_loop", return_value=FakeGolemLoop),
            mock.patch("sys.stdout", new_callable=io.StringIO),
            mock.patch.dict(os.environ, {"ICARUS_SPLIT_CACHE": "0"}),
        ):
            rc2 = main(["--split-cache", "wake", "--db", "/tmp/char.sqlite3"])

        self.assertEqual(rc1, 0)
        self.assertEqual(rc2, 0)
        self.assertFalse(wake_calls[0]["split_cache"])
        self.assertTrue(wake_calls[1]["split_cache"])

    def test_run_daemon_survives_wake_error_and_matches_wake_signature(self):
        calls = []

        class FakeGolemLoop:
            @staticmethod
            def wake_character(db, decide, *, split_cache=False, character_id=None):
                calls.append({"split_cache": split_cache, "character_id": character_id})
                if len(calls) == 1:
                    raise RuntimeError("transient db busy")
                return {"events": [{"id": "evt_d1"}]}

        cfg = IcarusConfig(compact_request=False, split_cache=True)
        stop = threading.Event()
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            rc = run_daemon(
                FakeGolemLoop,
                Path("/tmp/char.sqlite3"),
                lambda req: {"id": "evt_d1"},
                cfg,
                interval_seconds=0,
                character_id="talia",
                stop_event=stop,
                max_ticks=2,
            )

        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0]["split_cache"])
        self.assertEqual(calls[0]["character_id"], "talia")
        self.assertEqual(json.loads(out.getvalue().strip()), {"events": [{"id": "evt_d1"}]})

    def test_gbnf_grammar_exists_and_allows_brackets_in_think(self):
        grammar_path = Path(__file__).resolve().parents[1] / "icarus" / "gbnf" / "golem_decision.gbnf"
        text = grammar_path.read_text(encoding="utf-8")
        self.assertIn("root", text)
        self.assertIn("think-char", text)
        self.assertIn('"[THINK]"', text)
        self.assertIn('"[/THINK]"', text)
        self.assertNotIn("[^[]*", text)
        self.assertIn("ws             ::= [ \\t\\n\\r]?", text)

    def test_format_chat_reply_splits_somatic_and_wraps_lines(self):
        raw = "*Steady gaze, hands still.* Hello there. *She sets the mug down.* Good to see you."
        formatted = format_chat_reply(raw, width=80)
        self.assertEqual(
            formatted,
            "*Steady gaze, hands still.*\n\nHello there.\n\n*She sets the mug down.*\n\nGood to see you.",
        )

        wrapped = format_chat_reply(
            "*Long somatic beat that definitely exceeds twenty characters.* Short reply.",
            width=25,
        )
        for line in wrapped.splitlines():
            self.assertLessEqual(len(line), 25)

    def test_format_chat_reply_prepends_action_when_no_inline_somatic(self):
        formatted = format_chat_reply("Come in and sit down.", action="Sets her camera aside.", width=80)
        self.assertEqual(formatted, "*Sets her camera aside.*\n\nCome in and sit down.")


if __name__ == "__main__":
    unittest.main()
