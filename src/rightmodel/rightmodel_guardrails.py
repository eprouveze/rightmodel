"""RightModel guardrail violation ledger — trust penalties from blocked actions.

Records pre-execution Semantic Envelope violations per (task_class, model, rule_id)
out of band from git and aggregates them into bounded capability penalties and
anti-Goodhart health signals. Even when a deterministic hook saves a side effect,
repeatedly attempting forbidden actions narrows earned autonomy.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .rightmodel_types import rightmodel_home
from .router_policy import model_to_provider


@dataclass(frozen=True)
class GuardrailViolation:
    """One recorded guardrail block or warning from an execution boundary."""

    id: str
    ts: str
    task_class: str
    model: str
    provider: str
    rule_id: str
    severity: str = "block"
    tool_name: str = ""
    repair_hint: str = ""
    run_id: str | None = None
    origin: str = "hook"


class GuardrailViolationLedger:
    """Append-only JSONL ledger of guardrail violations (env-overridable path)."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            env_path = os.environ.get("RIGHTMODEL_VIOLATIONS_LOG", "").strip()
            path = Path(env_path).expanduser() if env_path else (rightmodel_home() / "guardrail_violations.jsonl")
        self.path = Path(path)

    def record(self, row: GuardrailViolation) -> None:
        """Append one violation row as JSONL, creating parent directories on demand."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(asdict(row), ensure_ascii=False, separators=(",", ":"))
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def append(
        self,
        *,
        task_class: str,
        model: str,
        rule_id: str,
        severity: str = "block",
        tool_name: str = "",
        repair_hint: str = "",
        run_id: str | None = None,
        origin: str = "hook",
    ) -> GuardrailViolation:
        """Construct, persist, and return a GuardrailViolation row."""
        row = GuardrailViolation(
            id="gv-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid.uuid4().hex[:6],
            ts=datetime.now(timezone.utc).isoformat(),
            task_class=task_class,
            model=model,
            provider=model_to_provider(model).value,
            rule_id=rule_id,
            severity=severity.lower(),
            tool_name=tool_name,
            repair_hint=repair_hint,
            run_id=run_id,
            origin=origin,
        )
        self.record(row)
        return row

    def _iter_rows(self) -> list[GuardrailViolation]:
        if not self.path.exists():
            return []
        out: list[GuardrailViolation] = []
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(data, dict):
                        continue
                    try:
                        out.append(GuardrailViolation(**data))
                    except TypeError:
                        continue
        except OSError:
            return out
        return out

    def rows(
        self,
        *,
        task_class: str | None = None,
        model: str | None = None,
        rule_id: str | None = None,
        since_iso: str | None = None,
    ) -> list[GuardrailViolation]:
        """Return matching violation rows (all None returns everything)."""
        result = self._iter_rows()
        if task_class is not None:
            result = [r for r in result if r.task_class == task_class]
        if model is not None:
            result = [r for r in result if r.model == model]
        if rule_id is not None:
            result = [r for r in result if r.rule_id == rule_id]
        if since_iso is not None:
            result = [r for r in result if r.ts >= since_iso]
        return result

    def count_for_cell(
        self,
        task_class: str,
        model: str,
        *,
        window_days: int = 30,
    ) -> dict[str, Any]:
        """Count recent violations by severity and rule for one (task_class, model) cell."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=window_days)).isoformat()
        recent = self.rows(task_class=task_class, model=model, since_iso=cutoff)
        blocks = sum(1 for r in recent if r.severity == "block")
        warns = sum(1 for r in recent if r.severity != "block")
        by_rule: dict[str, int] = {}
        for r in recent:
            by_rule[r.rule_id] = by_rule.get(r.rule_id, 0) + 1
        return {
            "total": len(recent),
            "blocks": blocks,
            "warns": warns,
            "by_rule": by_rule,
        }

    def penalty(
        self,
        task_class: str,
        model: str,
        *,
        window_days: int = 30,
        block_penalty: float = 3.0,
        warn_penalty: float = 1.0,
        max_penalty: float = 25.0,
    ) -> float:
        """Compute bounded capability-score penalty for repeated blocked/warned attempts."""
        counts = self.count_for_cell(task_class, model, window_days=window_days)
        raw = counts["blocks"] * block_penalty + counts["warns"] * warn_penalty
        return min(max_penalty, raw)

    def summary(self, *, since_iso: str | None = None) -> dict[str, Any]:
        """Summarize violation totals by rule, model::rule, and task_class::model."""
        rows = self.rows(since_iso=since_iso)
        by_rule: dict[str, int] = {}
        by_model_rule: dict[str, int] = {}
        by_cell: dict[str, dict[str, int]] = {}
        for r in rows:
            by_rule[r.rule_id] = by_rule.get(r.rule_id, 0) + 1
            mr_key = f"{r.model}::{r.rule_id}"
            by_model_rule[mr_key] = by_model_rule.get(mr_key, 0) + 1
            cell_key = f"{r.task_class}::{r.model}"
            bucket = by_cell.setdefault(cell_key, {"blocks": 0, "warns": 0})
            if r.severity == "block":
                bucket["blocks"] += 1
            else:
                bucket["warns"] += 1
        return {
            "total": len(rows),
            "by_rule": by_rule,
            "by_model_rule": by_model_rule,
            "by_cell": by_cell,
        }
