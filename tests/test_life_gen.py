"""Unit tests for the multi-day synthetic life generator (`training/life_gen/`)."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
