"""Unit tests for the multi-day synthetic life generator (`training/life_gen/`)."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from unittest import mock

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
LIFE_GEN_DIR = REPO_ROOT / "training" / "life_gen"
if str(LIFE_GEN_DIR) not in sys.path:
    sys.path.insert(0, str(LIFE_GEN_DIR))

import day_schedule  # noqa: E402
import export_lives  # noqa: E402
import life_runner  # noqa: E402
import teachers  # noqa: E402


class TestLifeGen(unittest.TestCase):
    def setUp(self) -> None:
        self.cards_dir = REPO_ROOT / "training" / "sim_gen" / "cards"
        self.card_a = self.cards_dir / "01_kenji_takahashi.yaml"
        self.card_b = self.cards_dir / "02_paloma_reyes.yaml"

    def test_schedule_spans_multiple_days_with_circadian_phases(self) -> None:
        ca = yaml.safe_load(self.card_a.read_text(encoding="utf-8"))
        cb = yaml.safe_load(self.card_b.read_text(encoding="utf-8"))
        beats = day_schedule.build_multi_day_schedule(ca, cb, days=3, seed=7, turns_per_exchange=2)

        days_seen = sorted({b.day_index for b in beats})
        self.assertEqual(days_seen, [1, 2, 3])
        phases = {b.phase for b in beats}
        self.assertTrue({"wake", "meal", "exchange", "milestone", "sleep"}.issubset(phases))

        # Timestamps must strictly advance
        ts = [life_runner.parse_iso_utc(b.at_iso) for b in beats]
        self.assertEqual(ts, sorted(ts))
        self.assertGreater((ts[-1] - ts[0]).total_seconds(), 48 * 3600)

    def test_parse_json_response_with_think_and_fences(self) -> None:
        raw = '[THINK]Body is tired, keep it brief.[/THINK]\n```json\n{"id": "e1", "action": "Nods."}\n```'
        parsed = teachers.parse_json_response(raw)
        self.assertEqual(parsed["id"], "e1")
        self.assertEqual(parsed["_think"], "Body is tired, keep it brief.")

    def test_beat_prompt_retry_recovers_and_falls_back(self) -> None:
        class _FlakyTeacher:
            def __init__(self, fail_times: int) -> None:
                self.calls = 0
                self.fail_times = fail_times

            def generate_beat_prompt(self, **_kwargs):
                self.calls += 1
                if self.calls <= self.fail_times:
                    raise RuntimeError("transient cli error")
                return {"text": "Recovered prompt", "topic": "recovered"}

        t1 = _FlakyTeacher(fail_times=2)
        out1 = life_runner._generate_beat_prompt_with_retry(
            t1,
            speaker_name="A",
            listener_name="B",
            day_index=1,
            phase="exchange",
            scene_time_str="Monday 12:00",
            seed_hint="Fallback hint",
            topic="fallback_topic",
            recent_summary="",
            max_retries=2,
        )
        self.assertEqual(out1, {"text": "Recovered prompt", "topic": "recovered"})
        self.assertEqual(t1.calls, 3)

        t2 = _FlakyTeacher(fail_times=5)
        out2 = life_runner._generate_beat_prompt_with_retry(
            t2,
            speaker_name="A",
            listener_name="B",
            day_index=1,
            phase="exchange",
            scene_time_str="Monday 12:00",
            seed_hint="Fallback hint",
            topic="fallback_topic",
            recent_summary="",
            max_retries=2,
        )
        self.assertEqual(out2, {"text": "Fallback hint", "topic": "fallback_topic"})
        self.assertEqual(t2.calls, 3)

    def test_system_prompt_has_valid_need_deferral_and_somatic_map_guidance(self) -> None:
        prompt = teachers.LIFE_DECISION_SYSTEM_PROMPT
        self.assertIn('"need": "<pressing_need>"', prompt)
        self.assertIn("experience.stimulus.somatic_map as {region: {sensation_name: int_0_to_100}}", prompt)
        self.assertIn("upper_back", prompt)
        self.assertIn("NEVER plurals like shoulders/eyes/hands", prompt)
        self.assertIn("always include, never omit", prompt)
        self.assertIn("On EVERY incoming (social/conversational) turn", prompt)

    def test_codex_cli_isolates_workdir_from_repo(self) -> None:
        teacher = teachers.TeacherBackend("codex-cli")
        captured: dict = {}

        def _fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_text('{"id": "e1", "_think": "ok", "body_check": {"ate": false, "slept": false, "sensation": "none"}}', encoding="utf-8")
            return mock.Mock(returncode=0, stderr="", stdout="")

        with mock.patch.object(teachers, "_find_cli_binary", return_value="/usr/bin/codex"):
            with mock.patch.object(teachers.subprocess, "run", side_effect=_fake_run):
                parsed = teacher._call_cli("sys", "usr")

        self.assertEqual(parsed["_think"], "ok")
        self.assertIn("--skip-git-repo-check", captured["cmd"])
        self.assertIn("-C", captured["cmd"])
        self.assertEqual(captured["kwargs"].get("cwd"), tempfile.gettempdir())

    def test_drain_pending_retries_missing_think_and_incoming_appraisal(self) -> None:
        gl = life_runner.load_golem_loop()
        sim_now = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)

        class _StepwiseTeacher:
            def __init__(self) -> None:
                self.calls = 0
                self.feedbacks: list = []

            def decide_turn(self, pending, *, phase_hint="", day_index=1, retry_feedback=None):
                self.calls += 1
                self.feedbacks.append(retry_feedback)
                eid = pending["event"]["id"]
                base = {
                    "id": eid,
                    "character_id": "01_kenji_takahashi",
                    "body_check": {"ate": False, "slept": False, "sensation": "none"},
                    "action": "Kenji glances up from the workbench.",
                    "reply": "Morning—coffee is still hot if you want a cup.",
                }
                if self.calls == 1:
                    return base  # Missing _think
                if self.calls == 2:
                    return {**base, "_think": "Still waking up, keep it warm and brief."}  # Missing appraisal
                return {
                    **base,
                    "_think": "Still waking up, keep it warm and brief.",
                    "appraisal": {"interest": 52},
                }

        with tempfile.TemporaryDirectory() as tmp:
            char_dir = Path(tmp) / "char"
            db_path, _, _ = life_runner._init_character_at(
                gl, char_dir, self.card_a, "01_kenji_takahashi", sim_now
            )
            life_runner._enqueue_event(
                gl,
                db_path,
                {
                    "id": "ev-in-1",
                    "kind": "incoming",
                    "from": "Paloma",
                    "text": "Morning, got a minute before the shop opens?",
                    "topic": "morning",
                },
                sim_now,
            )
            teacher = _StepwiseTeacher()
            trace_path = Path(tmp) / "think_trace.jsonl"
            decisions = life_runner._drain_pending(
                gl,
                db_path,
                "01_kenji_takahashi",
                sim_now,
                teacher,
                trace_path,
                day_index=1,
                phase_hint="exchange",
                max_retries=3,
            )
            self.assertEqual(teacher.calls, 3)
            self.assertIn("_think", teacher.feedbacks[1] or "")
            self.assertIn("appraisal", teacher.feedbacks[2] or "")
            self.assertEqual(len(decisions), 1)
            self.assertEqual(decisions[0].get("appraisal"), {"interest": 52})
            traces = [json.loads(l) for l in trace_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(traces), 1)
            self.assertIn("Still waking up", traces[0]["think"])

    def test_end_to_end_multi_day_mock_life_and_export(self) -> None:
        gl = life_runner.load_golem_loop()
        teacher = teachers.TeacherBackend("mock")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs_dir = tmp_path / "runs"
            life_dir = runs_dir / "life_001_test"

            res = life_runner.run_pair_life(
                gl,
                life_id="life_001_test",
                life_dir=life_dir,
                card_a_path=self.card_a,
                card_b_path=self.card_b,
                teacher=teacher,
                days=3,
                turns_per_exchange=2,
                start_at=datetime(2026, 11, 1, 7, 0, tzinfo=timezone.utc),
                seed=11,
            )
            self.assertEqual(res.status, "completed", res.error)
            self.assertGreater(res.turns_resolved, 20)
            self.assertTrue((life_dir / "_complete.json").is_file())
            self.assertTrue((life_dir / "think_trace.jsonl").is_file())

            # Verify both SQLite DBs accumulated real multi-day events, activities, and memories
            dbs = sorted(life_dir.glob("*/runtime.sqlite3"))
            self.assertEqual(len(dbs), 2)
            total_events = 0
            total_activities = 0
            total_memories = 0
            for db in dbs:
                conn = sqlite3.connect(db)
                try:
                    ev_cnt = conn.execute("SELECT COUNT(*) FROM events WHERE status='resolved'").fetchone()[0]
                    act_cnt = conn.execute("SELECT COUNT(*) FROM activities").fetchone()[0]
                    mem_cnt = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
                    total_events += ev_cnt
                    total_activities += act_cnt
                    total_memories += mem_cnt
                finally:
                    conn.close()
            self.assertGreater(total_events, 20)
            self.assertGreater(total_activities, 0)
            self.assertGreater(total_memories, 0)

            # Verify resumability skips already-completed life
            res2 = life_runner.run_pair_life(
                gl,
                life_id="life_001_test",
                life_dir=life_dir,
                card_a_path=self.card_a,
                card_b_path=self.card_b,
                teacher=teacher,
                days=3,
                turns_per_exchange=2,
                seed=11,
            )
            self.assertEqual(res2.status, "skipped")

            # Verify export produces valid sim_decide JSONL records with [THINK]
            records, stats = export_lives.export_life_runs(runs_dir, compact_ratio=0.5, seed=5)
            self.assertEqual(stats["lives_exported"], 1)
            self.assertEqual(stats["dbs_exported"], 2)
            self.assertEqual(len(records), total_events)
            self.assertTrue(any(r["messages"][2]["content"].startswith("[THINK]") for r in records))
            self.assertIn("incoming", stats["event_kinds"])
            self.assertIn("world", stats["event_kinds"])

    def test_resume_mid_exchange_reuses_existing_events(self) -> None:
        """Resuming after a failure on turn t1 must reuse t0 from SQLite instead of colliding on event ID."""
        gl = life_runner.load_golem_loop()
        base_teacher = teachers.TeacherBackend("mock")

        class _MidExchangeFailingTeacher:
            provider = "mock"
            model = "mock"

            def __init__(self) -> None:
                self.prompt_calls = 0
                self.fail_on_t1 = True

            def generate_beat_prompt(self, **kwargs):
                self.prompt_calls += 1
                out = base_teacher.generate_beat_prompt(**kwargs)
                return {"text": f"{out['text']} (attempt {self.prompt_calls})", "topic": out["topic"]}

            def decide_turn(self, pending, *, phase_hint="", day_index=1, retry_feedback=None):
                eid = str((pending.get("event") or {}).get("id") or "")
                if self.fail_on_t1 and "-t1-" in eid:
                    raise RuntimeError("simulated mid-exchange failure on t1")
                return base_teacher.decide_turn(
                    pending, phase_hint=phase_hint, day_index=day_index, retry_feedback=retry_feedback
                )

        teacher = _MidExchangeFailingTeacher()

        with tempfile.TemporaryDirectory() as tmp:
            life_dir = Path(tmp) / "life_resume_test"
            res1 = life_runner.run_pair_life(
                gl,
                life_id="life_resume_test",
                life_dir=life_dir,
                card_a_path=self.card_a,
                card_b_path=self.card_b,
                teacher=teacher,
                days=1,
                turns_per_exchange=2,
                start_at=datetime(2026, 11, 1, 7, 0, tzinfo=timezone.utc),
                seed=11,
                max_retries=0,
            )
            self.assertEqual(res1.status, "failed")
            self.assertIn("-t1-", res1.error)

            # Now allow t1 to succeed and resume; must not hit 'Event ID already exists with different contents'
            teacher.fail_on_t1 = False
            res2 = life_runner.run_pair_life(
                gl,
                life_id="life_resume_test",
                life_dir=life_dir,
                card_a_path=self.card_a,
                card_b_path=self.card_b,
                teacher=teacher,
                days=1,
                turns_per_exchange=2,
                start_at=datetime(2026, 11, 1, 7, 0, tzinfo=timezone.utc),
                seed=11,
                max_retries=1,
            )
            self.assertEqual(res2.status, "completed", res2.error)
            self.assertTrue((life_dir / "_complete.json").is_file())

    def test_multi_night_pause_resume_and_pairs_per_run(self):
        if not life_runner.DEFAULT_SIMULACRA_DIR.is_dir():
            self.skipTest("External Simulacra checkout not available")

        import threading

        gl = life_runner.load_golem_loop(life_runner.DEFAULT_SIMULACRA_DIR)
        teacher = teachers.TeacherBackend("mock")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            life_dir = tmp / "life_pause_test"
            stop = threading.Event()
            stop.set()  # Trigger immediate graceful pause before beat 0

            res_paused = life_runner.run_pair_life(
                gl,
                life_id="life_pause_test",
                life_dir=life_dir,
                card_a_path=self.card_a,
                card_b_path=self.card_b,
                teacher=teacher,
                days=1,
                turns_per_exchange=2,
                seed=7,
                stop_event=stop,
            )
            self.assertEqual(res_paused.status, "paused")
            self.assertTrue((life_dir / "life_state.json").is_file())
            self.assertFalse((life_dir / "_complete.json").is_file())

            # Resume next night without stop_event -> finishes cleanly
            res_done = life_runner.run_pair_life(
                gl,
                life_id="life_pause_test",
                life_dir=life_dir,
                card_a_path=self.card_a,
                card_b_path=self.card_b,
                teacher=teacher,
                days=1,
                turns_per_exchange=2,
                seed=7,
            )
            self.assertEqual(res_done.status, "completed", res_done.error)
            self.assertTrue((life_dir / "_complete.json").is_file())

            # Verify --pairs-per-run skips completed pairs and runs the next batch
            out_dir = tmp / "multi_night"
            rc1 = life_runner.main(
                [
                    "--provider", "mock",
                    "--cards-dir", str(REPO_ROOT / "training" / "sim_gen" / "cards"),
                    "--out-dir", str(out_dir),
                    "--days", "1",
                    "--turns-per-exchange", "2",
                    "--max-pairs", "3",
                    "--pairs-per-run", "1",
                    "--workers", "1",
                ]
            )
            self.assertEqual(rc1, 0)
            completed_night1 = list(out_dir.glob("*/_complete.json"))
            self.assertEqual(len(completed_night1), 1)

            rc2 = life_runner.main(
                [
                    "--provider", "mock",
                    "--cards-dir", str(REPO_ROOT / "training" / "sim_gen" / "cards"),
                    "--out-dir", str(out_dir),
                    "--days", "1",
                    "--turns-per-exchange", "2",
                    "--max-pairs", "3",
                    "--pairs-per-run", "1",
                    "--workers", "1",
                ]
            )
            self.assertEqual(rc2, 0)
            completed_night2 = list(out_dir.glob("*/_complete.json"))
            self.assertEqual(len(completed_night2), 2)

    def test_shard_splits_pairs_into_disjoint_slices(self):
        import io
        from contextlib import redirect_stdout

        buf1, buf2, buf_all = io.StringIO(), io.StringIO(), io.StringIO()
        base_args = [
            "--provider", "mock",
            "--cards-dir", str(REPO_ROOT / "training" / "sim_gen" / "cards"),
            "--dry-run",
        ]
        with redirect_stdout(buf_all):
            life_runner.main(base_args)
        with redirect_stdout(buf1):
            life_runner.main(base_args + ["--shard", "1/2"])
        with redirect_stdout(buf2):
            life_runner.main(base_args + ["--shard", "2/2"])

        ids_all = {p["life_id"] for p in json.loads(buf_all.getvalue())["plan"]}
        ids_1 = {p["life_id"] for p in json.loads(buf1.getvalue())["plan"]}
        ids_2 = {p["life_id"] for p in json.loads(buf2.getvalue())["plan"]}
        self.assertEqual(ids_1 & ids_2, set())
        self.assertEqual(ids_1 | ids_2, ids_all)
        self.assertEqual(len(ids_1), len(ids_2))


if __name__ == "__main__":
    unittest.main()
