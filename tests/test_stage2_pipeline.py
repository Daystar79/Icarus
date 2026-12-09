import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SIM_GEN_DIR = REPO_ROOT / "training" / "sim_gen"
TRAINING_DIR = REPO_ROOT / "training"
for p in (SIM_GEN_DIR, TRAINING_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import batch_runner  # noqa: E402
import sim_arena  # noqa: E402


class TestStage2ScenarioSlices(unittest.TestCase):
    def test_mechanisms_slice_valid_jsonl(self):
        path = SIM_GEN_DIR / "slices" / "scenarios_stage2_mechanisms.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(rows), 12)
        for row in rows:
            self.assertIn("opener", row)
            self.assertTrue(row.get("seed_memories_a") or row.get("seed_memories_b"))
            self.assertIn("world_stimulus", row)

    def test_solo_idle_slice_valid_jsonl(self):
        path = SIM_GEN_DIR / "slices" / "scenarios_stage2_solo_idle.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(rows), 10)
        for row in rows:
            self.assertEqual(row.get("mode"), "solo")
            steps = row.get("steps")
            self.assertIsInstance(steps, list)
            self.assertGreaterEqual(len(steps), 4)
            kinds = {st.get("kind") for st in steps}
            self.assertIn("idle", kinds)


class TestStage2BatchRunnerExtensions(unittest.TestCase):
    def test_collect_card_paths_multiple_dirs(self):
        spec = f"{SIM_GEN_DIR / 'cards'},{SIM_GEN_DIR / 'cards_cast2'}"
        cards = batch_runner.collect_card_paths(spec)
        self.assertEqual(len(cards), 40)
        self.assertEqual(len({c.resolve() for c in cards}), 40)

    def test_write_seed_memory_log_groups_by_kind(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "seed_log.yaml"
            written = batch_runner.write_seed_memory_log(
                [
                    {"id": "m1", "kind": "detailed", "summary": "Remember the fuse.", "reason": "Safety", "cues": ["fuse"]},
                    {"id": "m2", "kind": "footnote", "summary": "Prefer tea.", "reason": "Habit", "cues": ["tea"]},
                ],
                out,
            )
            self.assertEqual(written, out)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertIn("detailed", data["memories"])
            self.assertIn("footnote", data["memories"])

    def test_run_episode_pair_with_seed_memories_and_scheduled_plan(self):
        if not (sim_arena.DEFAULT_SIMULACRA_DIR / "scripts").is_dir():
            self.skipTest("Simulacra checkout not available")
        gl = sim_arena.load_golem_loop(sim_arena.DEFAULT_SIMULACRA_DIR)
        cards = batch_runner.collect_card_paths(SIM_GEN_DIR / "cards")
        scenario = {
            "opener": "The space heater in the workshop tripped the breaker again.",
            "world_stimulus": {"fatigue": 55, "stress": 40},
            "seed_memories_a": [
                {
                    "id": "mem_breaker",
                    "kind": "detailed",
                    "summary": "An uninspected space heater nearly burned the workshop ledger.",
                    "reason": "Safety boundary",
                    "cues": ["heater", "workshop", "breaker"],
                }
            ],
            "scheduled_events": [
                {
                    "after_turn": 2,
                    "target": "a",
                    "kind": "plan",
                    "advance_minutes": 15,
                    "context": "Courier cutoff alarm.",
                }
            ],
            "turns": 2,
            "turn_minutes": 3,
            "idle_interval_turns": 0,
        }
        spec = batch_runner.EpisodeSpec(
            episode_id="s2_pair_test",
            pass_idx=1,
            scenario_idx=1,
            card_a=cards[0],
            card_b=cards[1],
            scenario=scenario,
            turns=2,
            turn_minutes=3,
        )
        seen_packets = []

        def fake_teacher(*, pending, **_kwargs):
            seen_packets.append(pending)
            ev = pending["event"]
            bc = {"ate": False, "slept": False, "sensation": "none"}
            if ev["kind"] == "incoming":
                return {"id": ev["id"], "body_check": bc, "action": "sets down mug", "reply": "No shortcuts on the breaker."}
            return {"id": ev["id"], "body_check": bc, "action": "checks the fuse box quietly"}

        start_at = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "runs"
            with mock.patch.object(batch_runner, "call_teacher_with_backoff", side_effect=fake_teacher):
                res = batch_runner.run_episode(
                    gl,
                    spec,
                    out_dir,
                    start_at=start_at,
                    api_base="http://local",
                    api_key="k",
                    model="m",
                    provider_name="local",
                    temperature=0.5,
                    timeout=30,
                    max_decision_retries=1,
                    use_json_mode=False,
                    delay_seconds=0.0,
                )
            self.assertEqual(res.status, "completed", res.error)
            # 1 world + 2 pair turns + 1 scheduled plan = 4 resolved turns
            self.assertEqual(res.turns_resolved, 4)
            kinds = [p["event"]["kind"] for p in seen_packets]
            self.assertIn("world", kinds)
            self.assertIn("incoming", kinds)
            self.assertIn("plan", kinds)
            # Verify Golem actually recalled the seeded memory on the incoming opener
            incoming_a = [p for p in seen_packets if p["event"]["kind"] == "incoming"][0]
            recalled_ids = [m["id"] for m in incoming_a.get("recalled_memories", [])]
            self.assertIn("mem_breaker", recalled_ids)

    def test_run_episode_solo_idle_and_plan_export(self):
        if not (sim_arena.DEFAULT_SIMULACRA_DIR / "scripts").is_dir():
            self.skipTest("Simulacra checkout not available")
        gl = sim_arena.load_golem_loop(sim_arena.DEFAULT_SIMULACRA_DIR)
        cards = batch_runner.collect_card_paths(SIM_GEN_DIR / "cards")
        scenario = {
            "mode": "solo",
            "world_stimulus": {"hunger": 70, "fatigue": 50},
            "world_context": "Empty kitchen at dusk.",
            "steps": [
                {"kind": "idle", "advance_minutes": 60},
                {"kind": "plan", "advance_minutes": 20, "context": "Cook dinner before reading."},
                {"kind": "idle", "advance_minutes": 90},
            ],
        }
        spec = batch_runner.EpisodeSpec(
            episode_id="s2_solo_test",
            pass_idx=1,
            scenario_idx=1,
            card_a=cards[2],
            card_b=cards[3],
            scenario=scenario,
            turns=3,
            turn_minutes=5,
        )

        def fake_teacher(*, pending, **_kwargs):
            ev = pending["event"]
            return {
                "id": ev["id"],
                "body_check": {"ate": False, "slept": False, "sensation": "none"},
                "action": "heats soup quietly",
            }

        start_at = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "runs"
            export_path = Path(tmp) / "solo.jsonl"
            with mock.patch.object(batch_runner, "call_teacher_with_backoff", side_effect=fake_teacher):
                res = batch_runner.run_episode(
                    gl,
                    spec,
                    out_dir,
                    start_at=start_at,
                    api_base="http://local",
                    api_key="k",
                    model="m",
                    provider_name="local",
                    temperature=0.5,
                    timeout=30,
                    max_decision_retries=1,
                    use_json_mode=False,
                    delay_seconds=0.0,
                )
            self.assertEqual(res.status, "completed", res.error)
            self.assertEqual(res.turns_resolved, 4)  # 1 initial world + 3 solo steps
            self.assertFalse((out_dir / "s2_solo_test" / "char_b.sqlite3").exists())
            n_dbs, n_recs, n_rej = batch_runner.export_completed_sessions(out_dir, export_path)
            self.assertEqual(n_dbs, 1)
            self.assertEqual(n_recs, 4)
            self.assertEqual(n_rej, 0)


if __name__ == "__main__":
    unittest.main()
