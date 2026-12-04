import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SIM_GEN_DIR = REPO_ROOT / "training" / "sim_gen"
if str(SIM_GEN_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_GEN_DIR))

import batch_runner  # noqa: E402


class TestBatchRunnerParsing(unittest.TestCase):
    def test_parse_plain_json(self):
        out = batch_runner.parse_teacher_response('{"id": "e1", "action": "nod", "reply": "Sure."}')
        self.assertEqual(out["id"], "e1")
        self.assertEqual(out["reply"], "Sure.")

    def test_parse_markdown_fenced_json(self):
        raw = '```json\n{"id": "e2", "action": "pause", "reply": "Wait a second."}\n```'
        out = batch_runner.parse_teacher_response(raw)
        self.assertEqual(out["id"], "e2")

    def test_parse_think_tag_extracted_to_underscore_think(self):
        raw = '[THINK]Keep it calm.[/THINK]{"id": "e3", "action": "exhale", "reply": "Alright."}'
        out = batch_runner.parse_teacher_response(raw)
        self.assertEqual(out["id"], "e3")
        self.assertEqual(out["_think"], "Keep it calm.")

    def test_parse_prose_wrapped_json_fallback(self):
        raw = 'Here is the decision:\n{"id": "e4", "action": "look", "reply": "Fine."}\nDone.'
        out = batch_runner.parse_teacher_response(raw)
        self.assertEqual(out["id"], "e4")

    def test_parse_invalid_raises(self):
        with self.assertRaises(ValueError):
            batch_runner.parse_teacher_response("no json here at all")


class TestScheduleAndEnv(unittest.TestCase):
    def test_schedule_unique_triples_across_repeats(self):
        cards = [Path(f"card_{i:02d}.yaml") for i in range(6)]
        scenarios = [{"opener": f"Line {i}", "turns": 10} for i in range(4)]
        sched = batch_runner.build_episode_schedule(cards, scenarios, repeats=3, seed=7)
        self.assertEqual(len(sched), 12)
        triples = set()
        for sp in sched:
            self.assertNotEqual(sp.card_a, sp.card_b)
            t = (sp.card_a, sp.card_b, sp.scenario_idx)
            self.assertNotIn(t, triples)
            triples.add(t)

    def test_schedule_override_offset_max(self):
        cards = [Path(f"card_{i:02d}.yaml") for i in range(4)]
        scenarios = [{"opener": f"Line {i}", "turns": 10} for i in range(5)]
        sched = batch_runner.build_episode_schedule(
            cards, scenarios, repeats=2, turns_override=16, offset=2, max_episodes=3
        )
        self.assertEqual(len(sched), 3)
        self.assertTrue(all(sp.turns == 16 for sp in sched))

    def test_load_dotenv_does_not_overwrite_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                '# comment\nexport TEST_ICARUS_A="hello"\nTEST_ICARUS_B=world\n',
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"TEST_ICARUS_A": "preset"}, clear=False):
                os.environ.pop("TEST_ICARUS_B", None)
                batch_runner.load_dotenv(env_file)
                self.assertEqual(os.environ["TEST_ICARUS_A"], "preset")
                self.assertEqual(os.environ["TEST_ICARUS_B"], "world")
                os.environ.pop("TEST_ICARUS_B", None)

    def test_provider_preset_and_override(self):
        args = batch_runner.parse_args(["--provider", "grok", "--model", "grok-3", "--json-mode"])
        with mock.patch.dict(os.environ, {"XAI_API_KEY": "secret"}, clear=False):
            name, base, key, model, json_mode = batch_runner.resolve_provider_settings(args)
        self.assertEqual(name, "grok")
        self.assertEqual(base, "https://api.x.ai/v1")
        self.assertEqual(key, "secret")
        self.assertEqual(model, "grok-3")
        self.assertTrue(json_mode)


class TestBackoffAndResumability(unittest.TestCase):
    def test_backoff_retries_429_and_falls_back_on_400_json_mode(self):
        http_400 = urllib.error.HTTPError(
            url="http://example.test/v1/chat/completions",
            code=400,
            msg="Bad Request",
            hdrs={},
            fp=io.BytesIO(b"response_format not supported"),
        )
        http_429 = urllib.error.HTTPError(
            url="http://example.test/v1/chat/completions",
            code=429,
            msg="Too Many Requests",
            hdrs={"Retry-After": "0"},
            fp=io.BytesIO(b"rate limited"),
        )

        ok_body = json.dumps(
            {"choices": [{"message": {"content": '{"id": "ev1", "action": "nod", "reply": "Ok."}'}}]}
        ).encode("utf-8")

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return ok_body

        side_effects = [http_400, http_429, _FakeResp()]
        with mock.patch("urllib.request.urlopen", side_effect=side_effects) as m_open, mock.patch("time.sleep"):
            dec = batch_runner.call_teacher_with_backoff(
                api_base="http://example.test/v1",
                api_key="k",
                model="m",
                pending={"event": {"id": "ev1"}},
                use_json_mode=True,
                base_backoff=0.01,
            )
        self.assertEqual(dec["id"], "ev1")
        self.assertEqual(m_open.call_count, 3)

    def test_run_episode_skips_when_complete_marker_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            spec = batch_runner.EpisodeSpec(
                episode_id="p01_s0001_a_b",
                pass_idx=1,
                scenario_idx=1,
                card_a=Path("a.yaml"),
                card_b=Path("b.yaml"),
                scenario={"opener": "hi", "turns": 2},
                turns=2,
                turn_minutes=2,
            )
            sess_dir = out_dir / spec.episode_id
            sess_dir.mkdir(parents=True)
            (sess_dir / "_complete.json").write_text('{"ok": true}', encoding="utf-8")

            res = batch_runner.run_episode(
                gl=None,
                spec=spec,
                out_dir=out_dir,
                start_at="2026-06-01T14:00:00Z",
                api_base="http://example.test/v1",
                api_key="k",
                model="m",
                provider_name="gemini",
                temperature=0.7,
                timeout=10,
                max_decision_retries=1,
                use_json_mode=False,
                delay_seconds=0.0,
            )
            self.assertEqual(res.status, "skipped")

    def test_cli_provider_presets_and_dispatch(self):
        args_c = batch_runner.parse_args(["--provider", "codex-cli"])
        name, base, key, model, json_mode = batch_runner.resolve_provider_settings(args_c)
        self.assertEqual(name, "codex-cli")
        self.assertEqual(base, "cli://codex")
        self.assertEqual(key, "cli")
        self.assertFalse(json_mode)

        args_g = batch_runner.parse_args(["--provider", "grok-cli"])
        name_g, base_g, key_g, model_g, _ = batch_runner.resolve_provider_settings(args_g)
        self.assertEqual(name_g, "grok-cli")
        self.assertEqual(base_g, "cli://grok")
        self.assertEqual(key_g, "cli")

        args_v = batch_runner.parse_args(["--provider", "vibe-cli"])
        name_v, base_v, key_v, model_v, _ = batch_runner.resolve_provider_settings(args_v)
        self.assertEqual(name_v, "vibe-cli")
        self.assertEqual(base_v, "cli://vibe")
        self.assertEqual(key_v, "cli")

        args_a = batch_runner.parse_args(["--provider", "agy-cli"])
        name_a, base_a, key_a, model_a, _ = batch_runner.resolve_provider_settings(args_a)
        self.assertEqual(name_a, "agy-cli")
        self.assertEqual(base_a, "cli://agy")
        self.assertEqual(key_a, "cli")

        fake_proc = mock.Mock(returncode=0, stdout='{"id":"e_cli","action":"Nods.","reply":"Alright."}', stderr="")
        with (
            mock.patch.object(batch_runner, "_find_cli_binary", return_value="/usr/bin/grok"),
            mock.patch.object(batch_runner.subprocess, "run", return_value=fake_proc) as m_run,
        ):
            out = batch_runner.call_teacher_with_backoff(
                api_base="cli://grok",
                api_key="cli",
                model="grok-cli",
                pending={"event": {"id": "e_cli"}},
            )
        self.assertEqual(out["id"], "e_cli")
        self.assertEqual(out["reply"], "Alright.")
        self.assertEqual(m_run.call_count, 1)

    def test_start_at_defaults_to_current_utc(self):
        args = batch_runner.parse_args([])
        self.assertEqual(args.start_at, "")


if __name__ == "__main__":
    unittest.main()
