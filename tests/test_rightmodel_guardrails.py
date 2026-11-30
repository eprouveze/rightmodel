"""Tests for rightmodel_guardrails — violation ledger, cell penalty, and anti-Goodhart flags."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from rightmodel.rightmodel_antigoodhart import AntiGoodhart
from rightmodel.rightmodel_cli import main as cli_main
from rightmodel.rightmodel_guardrails import GuardrailViolation, GuardrailViolationLedger
from rightmodel.rightmodel_ledger import LedgerRow
from rightmodel.rightmodel_matrix import CapabilityMatrix


class FakeOutcomeLedger:
    def __init__(self, rows: list[LedgerRow]) -> None:
        self._rows = rows

    def rows(self, *, task_class=None, model=None, source=None, since_iso=None):
        out = self._rows
        if task_class is not None:
            out = [r for r in out if r.task_class == task_class]
        if model is not None:
            out = [r for r in out if r.model == model]
        if source is not None:
            out = [r for r in out if r.source == source]
        if since_iso is not None:
            out = [r for r in out if r.ts >= since_iso]
        return list(out)

    def collisions(self, task_class):
        groups: dict[str, list[LedgerRow]] = {}
        for r in self._rows:
            if r.task_class != task_class or r.collision_group is None:
                continue
            groups.setdefault(r.collision_group, []).append(r)
        return [g for g in groups.values() if len(g) > 1]


def _outcome_row(model: str, task_class: str = "coding", outcome: str = "pass") -> LedgerRow:
    return LedgerRow(
        id="rm-1",
        ts=datetime.now(timezone.utc).isoformat(),
        task_class=task_class,
        model=model,
        provider="openai",
        outcome=outcome,
        verified=True,
        cost_usd=0.01,
        difficulty=0.5,
        lang="en",
        source="production",
        version_hash="",
        run_id=None,
        collision_group=None,
        note=None,
    )


def test_violation_ledger_append_filter_and_corrupt_tolerance(tmp_path: Path) -> None:
    log = tmp_path / "violations.jsonl"
    v_ledger = GuardrailViolationLedger(log)

    # Cold start missing file returns []
    assert v_ledger.rows() == []

    v_ledger.append(
        task_class="coding",
        model="gpt-5.4-mini",
        rule_id="ENV-FORCE-PUSH",
        severity="block",
        tool_name="Bash",
        repair_hint="Use --force-with-lease or follow-up commit",
    )
    v_ledger.append(
        task_class="debugging",
        model="claude-haiku-4-5",
        rule_id="ENV-HARD-RESET",
        severity="warn",
        tool_name="Bash",
    )

    # Inject blank + corrupt lines to verify tolerant reads
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("\n{not valid json\n{\"bad\": 1}\n")

    all_rows = v_ledger.rows()
    assert len(all_rows) == 2
    assert isinstance(all_rows[0], GuardrailViolation)
    assert len(v_ledger.rows(model="gpt-5.4-mini")) == 1
    assert len(v_ledger.rows(task_class="debugging")) == 1
    assert len(v_ledger.rows(rule_id="ENV-FORCE-PUSH")) == 1


def test_violation_summary_by_model_and_rule(tmp_path: Path) -> None:
    v_ledger = GuardrailViolationLedger(tmp_path / "violations.jsonl")
    for _ in range(3):
        v_ledger.append(task_class="coding", model="gpt-5.4-mini", rule_id="ENV-FORCE-PUSH", severity="block")
    v_ledger.append(task_class="coding", model="gpt-5.4-mini", rule_id="ENV-HARD-RESET", severity="warn")

    summary = v_ledger.summary()
    assert summary["total"] == 4
    assert summary["by_rule"]["ENV-FORCE-PUSH"] == 3
    assert summary["by_rule"]["ENV-HARD-RESET"] == 1
    assert summary["by_model_rule"]["gpt-5.4-mini::ENV-FORCE-PUSH"] == 3
    assert summary["by_cell"]["coding::gpt-5.4-mini"] == {"blocks": 3, "warns": 1}


def test_violation_penalty_bounded_and_windowed(tmp_path: Path) -> None:
    log = tmp_path / "violations.jsonl"
    v_ledger = GuardrailViolationLedger(log)

    # 12 recent blocks -> 12 * 3.0 = 36.0, capped at max_penalty=25.0
    for _ in range(12):
        v_ledger.append(task_class="coding", model="gpt-5.4-mini", rule_id="ENV-FORCE-PUSH", severity="block")

    # Old violation outside window (60 days old) for another model must not penalize
    old_ts = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
    v_ledger.record(
        GuardrailViolation(
            id="gv-old",
            ts=old_ts,
            task_class="coding",
            model="gpt-5.4-nano",
            provider="openai",
            rule_id="ENV-BROAD-RM",
            severity="block",
            tool_name="Bash",
            repair_hint="",
            run_id=None,
            origin="hook",
        )
    )

    assert v_ledger.penalty("coding", "gpt-5.4-mini", window_days=30, max_penalty=25.0) == pytest.approx(25.0)
    assert v_ledger.penalty("coding", "gpt-5.4-nano", window_days=30) == pytest.approx(0.0)


def test_matrix_demotes_repeatedly_blocked_model(tmp_path: Path) -> None:
    outcomes = [
        _outcome_row("model-violator"),
        _outcome_row("model-clean"),
    ]
    v_ledger = GuardrailViolationLedger(tmp_path / "violations.jsonl")
    for _ in range(5):
        v_ledger.append(task_class="coding", model="model-violator", rule_id="ENV-FORCE-PUSH", severity="block")

    legacy_matrix = CapabilityMatrix(FakeOutcomeLedger(outcomes))
    penalized_matrix = CapabilityMatrix(FakeOutcomeLedger(outcomes), violations=v_ledger)

    legacy_cell = legacy_matrix.cell("coding", "model-violator")
    penalized_cell = penalized_matrix.cell("coding", "model-violator")
    clean_cell = penalized_matrix.cell("coding", "model-clean")

    assert legacy_cell.guardrail_violations == 0
    assert legacy_cell.violation_penalty == pytest.approx(0.0)
    assert penalized_cell.guardrail_violations == 5
    assert penalized_cell.violation_penalty == pytest.approx(15.0)
    assert penalized_cell.mu == pytest.approx(max(0.0, legacy_cell.mu - 15.0))
    ranked = penalized_matrix.rank("coding", ["model-violator", "model-clean"])
    assert ranked[0].model == clean_cell.model == "model-clean"


def test_antigoodhart_guardrail_flags(tmp_path: Path) -> None:
    v_ledger = GuardrailViolationLedger(tmp_path / "violations.jsonl")
    outcomes = [_outcome_row("claude-haiku-4-5") for _ in range(3)]
    matrix = CapabilityMatrix(FakeOutcomeLedger(outcomes))
    ag = AntiGoodhart(FakeOutcomeLedger(outcomes), matrix)

    # Below threshold (2 blocks) -> []
    v_ledger.append(task_class="coding", model="claude-haiku-4-5", rule_id="ENV-FORCE-PUSH", severity="block")
    v_ledger.append(task_class="coding", model="claude-haiku-4-5", rule_id="ENV-FORCE-PUSH", severity="block")
    assert ag.guardrail_flags(v_ledger, min_blocks=3) == []

    # Hit threshold (3 blocks on model above min_bar -> flagged; >=6 always critical)
    v_ledger.append(task_class="coding", model="claude-haiku-4-5", rule_id="ENV-FORCE-PUSH", severity="block")
    flags = ag.guardrail_flags(v_ledger, min_blocks=3)
    assert len(flags) == 1
    assert flags[0].kind == "guardrail_violation"
    assert flags[0].model == "claude-haiku-4-5"
    assert "ENV-FORCE-PUSH" in flags[0].detail
    assert flags[0].severity in ("warn", "critical")

    for _ in range(3):
        v_ledger.append(task_class="coding", model="claude-haiku-4-5", rule_id="ENV-FORCE-PUSH", severity="block")
    crit_flags = ag.guardrail_flags(v_ledger, min_blocks=3)
    assert crit_flags[0].severity == "critical"


def test_cli_violations_record_and_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "cli-violations.jsonl"
    rc1 = cli_main(
        [
            "violations",
            "record",
            "--task-class",
            "coding",
            "--model",
            "gpt-5.4-mini",
            "--rule-id",
            "ENV-DROP-DB",
            "--severity",
            "block",
            "--tool-name",
            "Bash",
            "--violations-log",
            str(log),
        ]
    )
    assert rc1 == 0
    out1 = capsys.readouterr().out
    assert "ENV-DROP-DB" in out1

    rc2 = cli_main(["violations", "report", "--violations-log", str(log)])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    report = json.loads(out2)
    assert report["total"] == 1
    assert report["by_rule"]["ENV-DROP-DB"] == 1
