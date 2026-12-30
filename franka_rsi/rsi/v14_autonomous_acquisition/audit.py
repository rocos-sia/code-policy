"""Crash-evident audit records. An external custodian can retain the head digest."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import uuid

from .registry import canonical, digest, write_json


class AuditChain:
    def __init__(self, log_dir, run_id=None):
        self.directory = Path(log_dir)
        self.path = self.directory / "audit_chain.jsonl"
        self.head = self.directory / "chain_head.json"
        self.run_id = run_id or (
            json.loads(self.head.read_bytes())["run_id"]
            if self.head.exists()
            else uuid.uuid4().hex
        )

    def _read(self):
        previous = None
        if self.path.exists():
            with self.path.open("rb") as f:
                for index, raw in enumerate(f, 1):
                    row = json.loads(raw)
                    if canonical(row) + b"\n" != raw:
                        raise ValueError(f"audit encoding changed at event {index}")
                    actual = row.pop("event_hash")
                    if (
                        actual != digest(canonical(row))
                        or row["run_id"] != self.run_id
                        or row["parent_event_id"] != (previous and previous["event_id"])
                        or row["prev_chain_hash"]
                        != (previous and previous["event_hash"])
                        or row["event_id"] != f"{self.run_id}:{index}"
                    ):
                        raise ValueError(f"audit mismatch at event {index}")
                    previous = dict(
                        run_id=self.run_id,
                        event_id=row["event_id"],
                        event_hash=actual,
                        count=index,
                    )
        expected = canonical(previous) + b"\n" if previous else None
        if expected != (self.head.read_bytes() if self.head.exists() else None):
            raise ValueError("chain head mismatch")
        return previous

    def verify(self, expected_hash=None):
        try:
            head = self._read()
            return bool(
                head and (expected_hash is None or head["event_hash"] == expected_hash)
            )
        except (OSError, ValueError, TypeError, KeyError):
            return False

    def append(
        self,
        kind,
        payload=None,
        *,
        input_digest=None,
        output_sha256=None,
        wall_s=0.0,
        tokens=0,
    ):
        self.directory.mkdir(parents=True, exist_ok=True)
        previous = self._read()
        index = 1 + (previous["count"] if previous else 0)
        payload = payload if payload is not None else {}
        event = dict(
            event_id=f"{self.run_id}:{index}",
            run_id=self.run_id,
            parent_event_id=previous and previous["event_id"],
            prev_chain_hash=previous and previous["event_hash"],
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            kind=kind,
            input_digest=input_digest or digest(canonical(previous)),
            output_sha256=output_sha256 or digest(canonical(payload)),
            wall_s=wall_s,
            tokens=tokens,
            payload=payload,
        )
        event["event_hash"] = digest(canonical(event))
        with self.path.open("ab") as f:
            f.write(canonical(event) + b"\n")
            f.flush()
            os.fsync(f.fileno())
        write_json(
            self.head,
            dict(
                run_id=self.run_id,
                event_id=event["event_id"],
                count=index,
                event_hash=event["event_hash"],
            ),
        )
        return event
