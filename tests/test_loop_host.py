import io
import json
import threading
import unittest
from pathlib import Path
from unittest import mock

from icarus.config import IcarusConfig
from icarus.loop_host import main, make_decide_callback, run_daemon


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
                '[THINK]Keep it brief [note 1].[/THINK]\n{"id":"evt_42","action":"Nods.","reply":"Fine."}',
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
        # First call uses base temperature; retry lowers temperature and appends feedback
        self.assertAlmostEqual(client.calls[0][1]["temperature"], 0.7)
        self.assertAlmostEqual(client.calls[1][1]["temperature"], 0.4)
        self.assertTrue(client.calls[0][1]["cache_prompt"])
        self.assertIsNotNone(client.calls[0][1]["grammar"])
        self.assertIn("failed validation", client.calls[1][0][-1]["content"])

    def test_make_decide_callback_catches_card_copy_leak_and_exhausts_retries(self):
        anchor = {
            "voice": {
                "baseline": "Speaks in clipped coastal cadences whenever harbor fog rolls past the seawall."
            }
        }
        bad = '{"id":"evt_99","reply":"She speaks in clipped coastal cadences whenever harbor fog rolls past the seawall."}'
        client = _FakeSLMClient([bad, bad])
        cfg = IcarusConfig(max_retries=1)
        decide = make_decide_callback(client, cfg)

        payload = {"identity_anchor": anchor, "event": {"id": "evt_99", "kind": "incoming", "context": "Hi"}}
        with self.assertRaises(RuntimeError) as ctx:
            decide(payload)
        self.assertIn("copies 8+ consecutive words", str(ctx.exception))
        self.assertEqual(len(client.calls), 2)

    def test_repetition_retry_raises_temperature_and_penalties(self):
        client = _FakeSLMClient(
            [
                '{"id":"evt_rep","reply":"Quiet now. You can stay close if you want; I will hear you."}',
                '{"id":"evt_rep","reply":"I put the mug down by the window."}',
            ]
        )
        cfg = IcarusConfig(temperature=0.7, frequency_penalty=0.4, presence_penalty=0.4, max_retries=2)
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
                '{"id":"evt_stress","reply":"Fair enough, you\'re right."}',
                '{"id":"evt_stress","reply":"Back off. I\'m not agreeing to that."}',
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
        ):
            rc1 = main(["wake", "--db", "/tmp/char.sqlite3"])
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


if __name__ == "__main__":
    unittest.main()
