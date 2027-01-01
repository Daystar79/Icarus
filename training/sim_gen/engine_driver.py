"""Real Simulacra Rust engine session driver via ``simulacra-cli``.

Never fakes physiology, arousal, pleasure, orgasm, or recovery in Python.
Every turn runs through the authoritative Rust binary at
``/mnt/Books/Source/Simulacra/rust/target/debug/simulacra-cli`` (override via
``SIMULACRA_CLI``).

Both the active character card and the adult partner card are initialized as
sibling profiles under a temporary ``characters_dir`` so the engine's own
``intimacy_render`` adult-partner check runs end to end.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CLI_PATH = Path("/mnt/Books/Source/Simulacra/rust/target/debug/simulacra-cli")


class EngineError(RuntimeError):
    """Raised when ``simulacra-cli`` fails or rejects a step."""


@dataclass
class PreparedTurn:
    event_id: str
    character_id: str
    at_iso: str
    event: dict[str, Any]
    packet: dict[str, Any]
    raw_pending: dict[str, Any]
    autonomic: dict[str, Any]
    effective_depiction: str
    rules: list[str]
    peaked: bool
    orgasm_recovery: int


def slugify_character_id(name: str, fallback: str = "char") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or fallback


def _verify_adult_card(card: dict[str, Any], label: str) -> None:
    age = card.get("age")
    if not isinstance(age, int) or isinstance(age, bool) or age < 21:
        raise ValueError(f"{label} violates Tier 1 age >= 21 rule: age={age!r}")
    if card.get("canon_adult") is not True:
        raise ValueError(f"{label} violates Tier 1 canon_adult=true rule")
    name_low = str(card.get("name", "")).lower()
    for banned in ("talia", "selene"):
        if banned in name_low:
            raise ValueError(f"{label} contains forbidden canonical name {banned!r}")


class RustEngineSession:
    """One isolated scene session backed by the real Rust Simulacra engine."""

    def __init__(
        self,
        card: dict[str, Any],
        partner_card: dict[str, Any],
        *,
        cli_path: Path | None = None,
        start_time: datetime | None = None,
    ) -> None:
        _verify_adult_card(card, f"card:{card.get('name')}")
        _verify_adult_card(partner_card, f"partner:{partner_card.get('name')}")

        self.cli_path = Path(cli_path or os.environ.get("SIMULACRA_CLI") or DEFAULT_CLI_PATH)
        if not self.cli_path.is_file():
            raise FileNotFoundError(
                f"simulacra-cli not found at {self.cli_path}. Build it with: "
                "cargo build --manifest-path /mnt/Books/Source/Simulacra/rust/Cargo.toml -p simulacra-cli"
            )

        self.card = dict(card)
        self.partner_card = dict(partner_card)
        self.character_id = slugify_character_id(str(card.get("name", "actor")), "actor")
        self.partner_id = slugify_character_id(str(partner_card.get("name", "partner")), "partner")
        if self.character_id == self.partner_id:
            self.partner_id = f"{self.partner_id}_p2"

        self.tmpdir = Path(tempfile.mkdtemp(prefix="icarus-rust-engine-"))
        self.characters_dir = self.tmpdir / "characters"
        self.characters_dir.mkdir(parents=True, exist_ok=True)
        # Ensure we start cleanly after init's Utc::now().
        self.now = start_time or (datetime.now(timezone.utc) + timedelta(seconds=5))
        self._closed = False

        try:
            self._init_profile(self.character_id, self.card)
            self._init_profile(self.partner_id, self.partner_card)
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "RustEngineSession":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _init_profile(self, cid: str, card_data: dict[str, Any]) -> None:
        staged = dict(card_data)
        staged["character_id"] = cid
        card_file = self.tmpdir / f"{cid}.yaml"
        card_file.write_text(yaml.safe_dump(staged, sort_keys=False, allow_unicode=True), encoding="utf-8")
        self._run_cli(
            cid,
            ["init", "--card", str(card_file)],
        )

    def _run_cli(self, cid: str, args: list[str]) -> dict[str, Any]:
        cmd = [
            str(self.cli_path),
            "--characters-dir",
            str(self.characters_dir),
            "--character-id",
            cid,
            *args,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise EngineError(f"simulacra-cli failed ({res.returncode}): {res.stderr.strip() or res.stdout.strip()}")
        out = res.stdout.strip()
        if not out:
            return {}
        try:
            parsed = json.loads(out)
        except json.JSONDecodeError as exc:
            raise EngineError(f"simulacra-cli returned non-JSON: {out[:300]}") from exc
        return parsed if isinstance(parsed, dict) else {"value": parsed}

    @staticmethod
    def _iso(dt: datetime) -> str:
        return dt.astimezone(timezone.utc).isoformat()

    def prepare_turn(
        self,
        *,
        event_id: str,
        kind: str,
        text: str,
        stimulus: dict[str, Any],
        elapsed_minutes: float = 2.0,
        depiction: str = "explicit",
        scene_characters: list[str] | None = None,
        require_explicit: bool = True,
    ) -> PreparedTurn:
        """Advance simulated time, feed event to Rust engine, and return resolved state."""
        if elapsed_minutes < 0:
            raise ValueError("elapsed_minutes must be non-negative")
        self.now = self.now + timedelta(minutes=elapsed_minutes)
        at_iso = self._iso(self.now)

        roster = scene_characters if scene_characters is not None else [self.character_id, self.partner_id]
        partner_name = self.partner_card.get("name")
        partner_age = self.partner_card.get("age")

        event: dict[str, Any] = {
            "id": event_id,
            "kind": kind,
            "at": at_iso,
            "depiction": depiction,
            "scene_characters": roster,
            "relationship_target": self.partner_id,
            "stimulus": stimulus,
        }
        if kind == "incoming":
            event["text"] = text
            event["person"] = f"{partner_name}, {partner_age}, adult"
        else:
            event["summary"] = text

        event_path = self.tmpdir / f"event_{event_id}.json"
        event_path.write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")

        prep = self._run_cli(
            self.character_id,
            ["prepare", "--event", str(event_path), "--at", at_iso],
        )
        if prep.get("status") != "pending":
            raise EngineError(f"Expected status='pending' from prepare, got: {prep}")

        packet = prep["request"]
        raw_pending = self._run_cli(self.character_id, ["pending"])

        app_render = raw_pending.get("app_render") or {}
        effective_depiction = str(app_render.get("depiction") or "sfw")
        if require_explicit and effective_depiction != "explicit":
            raise EngineError(
                f"Silent depiction fallback detected! Requested 'explicit', "
                f"engine resolved '{effective_depiction}' for event {event_id} "
                f"(scene_characters={roster})"
            )

        tick = raw_pending.get("tick") or {}
        snapshot = tick.get("psychosomatic_snapshot") or {}
        autonomic = snapshot.get("autonomic_state") or {}
        rules = list((tick.get("golem_meta") or {}).get("triggered_rules") or [])

        return PreparedTurn(
            event_id=event_id,
            character_id=self.character_id,
            at_iso=at_iso,
            event=event,
            packet=packet,
            raw_pending=raw_pending,
            autonomic=autonomic,
            effective_depiction=effective_depiction,
            rules=rules,
            peaked=bool(autonomic.get("orgasm")),
            orgasm_recovery=int(autonomic.get("orgasm_recovery") or 0),
        )

    def resolve_turn(self, decision_text: str) -> dict[str, Any]:
        """Submit the teacher's decision (optional [THINK] + JSON) to the Rust engine."""
        at_iso = self._iso(self.now)
        dec_path = self.tmpdir / "decision.txt"
        dec_path.write_text(decision_text, encoding="utf-8")
        return self._run_cli(
            self.character_id,
            ["resolve", str(dec_path), "--receipt", "--body-feedback", "--at", at_iso],
        )

    def status(self) -> dict[str, Any]:
        return self._run_cli(self.character_id, ["status"])
