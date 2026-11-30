"""Tests for the RightModel System-1 decision lane (One-Second Boundary, taint, fallback)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from rightmodel import rightmodel_quality
from rightmodel.action_receipt import TaintClass
from rightmodel.circuit_breaker import CircuitBreaker
from rightmodel.rightmodel_ledger import RightModelLedger, is_independently_reviewed
from rightmodel.rightmodel_system1 import (
    DEFAULT_BATCH_DEADLINE_S,
    DEFAULT_PARAPHRASE_FLIP_LIMIT,
    DEFAULT_POLICY_FLIP_LIMIT,
    DEFAULT_SYSTEM1_ENGINES,
    DEFAULT_UNCERTAINTY_BAND,
    EXTERNAL_SYSTEM1_DEFAULT_TAINTS,
    MAX_SCORE_ITEMS,
    NO_OPINION,
    System1Engine,
    System1Locality,
    System1Router,
    assert_ledger_settlement_allowed,
    check_system1_taint,
    evaluate_regression_gate,
    interpret_noul,
    validate_choice_options,
)
from rightmodel.rightmodel_types import (
    SYSTEM1_SCORING_MODE,
    SYSTEM1_TASK_CLASSES,
    TASK_CLASSES,
    Outcome,
    System1TaskClass,
    is_system1_model,
    is_system1_task_class,
)
from rightmodel.router_policy import (
    Provider,
    check as router_policy_check,
    clear_run,
    model_to_provider,
    propagate,
)


# --------------------------------------------------------------------------- types & taxonomy


def test_system1_task_classes_preserve_frozen_v1_task_classes() -> None:
    assert len(TASK_CLASSES) == 10
    assert SYSTEM1_TASK_CLASSES == ("system1_noul", "system1_choice", "system1_score")
    assert {tc.value for tc in System1TaskClass} == set(SYSTEM1_TASK_CLASSES)
    assert SYSTEM1_SCORING_MODE == {
        "system1_noul": "auto",
        "system1_choice": "auto",
        "system1_score": "auto",
    }
    assert is_system1_task_class("system1_noul") is True
    assert is_system1_task_class("system1_choice") is True
    assert is_system1_task_class("system1_score") is True
    assert is_system1_task_class("coding") is False
    assert is_system1_model("jev-1.13.0") is True
    assert is_system1_model("typesafe-rerank-1") is True
    assert is_system1_model("local-heuristic") is True
    assert is_system1_model("system1-qwen") is True
    assert is_system1_model("system1_noul") is True
    assert is_system1_model("claude-sonnet-4-6") is False


# --------------------------------------------------------------------------- taint enforcement


def test_auth_secrets_unconditionally_blocked_everywhere() -> None:
    with pytest.raises(ValueError, match="AUTH_SECRETS"):
        System1Engine(
            engine_id="local-heuristic",
            provider="local",
            locality=System1Locality.LOCAL_HEURISTIC,
            cost_per_call_usd=0.0,
            allowed_taints=frozenset({TaintClass.PUBLIC, TaintClass.AUTH_SECRETS}),
        )

    for locality in System1Locality:
        engine = System1Engine(
            engine_id=f"test-{locality.value}",
            provider="local" if locality == System1Locality.LOCAL_HEURISTIC else "typesafe",
            locality=locality,
            cost_per_call_usd=0.0,
            allowed_taints=frozenset(
                t for t in TaintClass if t is not TaintClass.AUTH_SECRETS
            ),
        )
        decision = check_system1_taint(engine, {TaintClass.AUTH_SECRETS})
        assert decision.blocked is True
        assert decision.allowed is False
        assert "auth_secrets" in (decision.block_reason or "").lower()

    for engine in DEFAULT_SYSTEM1_ENGINES:
        dec = check_system1_taint(engine, {TaintClass.AUTH_SECRETS})
        assert dec.blocked is True

    # Run-scoped propagation also blocks AUTH_SECRETS
    run_id = "sys1-auth-run"
    try:
        propagate(run_id, {TaintClass.AUTH_SECRETS})
        for engine in DEFAULT_SYSTEM1_ENGINES:
            dec = check_system1_taint(engine, {TaintClass.PUBLIC}, run_id=run_id)
            assert dec.blocked is True
    finally:
        clear_run(run_id)


@pytest.mark.parametrize(
    "sensitive_taint",
    [
        TaintClass.PAYMENT_DATA,
        TaintClass.CUSTOMER_PII,
        TaintClass.PROSPECT_PII,
        TaintClass.VOICE_DNA,
        TaintClass.FAMILY_PERSONAL,
        TaintClass.INFERRED_PII,
        TaintClass.UNPUBLISHED_STRATEGY,
        TaintClass.STEALTH_IDENTITY_LINKAGE,
        TaintClass.REPLY_CONTENT,
    ],
)
def test_sensitive_taints_denied_by_default_on_external_system1_engines(
    sensitive_taint: TaintClass,
) -> None:
    external_engines = [
        e for e in DEFAULT_SYSTEM1_ENGINES if e.locality == System1Locality.EXTERNAL
    ]
    assert {e.engine_id for e in external_engines} >= {
        "jev-1.13.0",
        "gpt-5.4-nano",
        "gemini-2.5-flash",
    }
    for engine in external_engines:
        dec = check_system1_taint(engine, {sensitive_taint})
        assert dec.blocked is True
        assert dec.allowed is False


def test_unknown_or_unnamed_taint_denied_by_default() -> None:
    for engine in DEFAULT_SYSTEM1_ENGINES:
        dec = check_system1_taint(engine, {"custom_secret_taint"})  # type: ignore[arg-type]
        assert dec.blocked is True
        assert dec.allowed is False


def test_zdr_and_self_hosted_explicitly_cleared_allow_voice_dna_only() -> None:
    for locality in (System1Locality.ZDR, System1Locality.SELF_HOSTED):
        cleared = System1Engine(
            engine_id=f"{locality.value}-reranker",
            provider="self_hosted",
            locality=locality,
            cost_per_call_usd=0.00001,
            allowed_taints=frozenset({TaintClass.PUBLIC, TaintClass.VOICE_DNA}),
        )
        assert check_system1_taint(cleared, {TaintClass.VOICE_DNA}).allowed is True
        assert check_system1_taint(cleared, {TaintClass.AUTH_SECRETS}).blocked is True
        assert check_system1_taint(cleared, {TaintClass.PAYMENT_DATA}).blocked is True


def test_public_internal_private_code_allowed_on_external_system1_and_policy() -> None:
    assert EXTERNAL_SYSTEM1_DEFAULT_TAINTS == frozenset(
        {TaintClass.PUBLIC, TaintClass.INTERNAL, TaintClass.PRIVATE_REPO_CODE}
    )
    assert model_to_provider("jev-1.13.0") == Provider.TYPESAFE
    assert router_policy_check("jev-1.13.0", {TaintClass.VOICE_DNA}).blocked is True
    assert router_policy_check("jev-1.13.0", {TaintClass.PUBLIC}).allowed is True
    assert router_policy_check("jev-1.13.0", {TaintClass.INTERNAL}).allowed is True
    assert router_policy_check("jev-1.13.0", {TaintClass.PRIVATE_REPO_CODE}).allowed is True

    jev_engine = next(e for e in DEFAULT_SYSTEM1_ENGINES if e.engine_id == "jev-1.13.0")
    for taint in (TaintClass.PUBLIC, TaintClass.INTERNAL, TaintClass.PRIVATE_REPO_CODE):
        dec = check_system1_taint(jev_engine, {taint})
        assert dec.allowed is True
        assert dec.blocked is False


def test_secrets_blocklist_blocks_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocklist = tmp_path / "secrets-blocklist.txt"
    blocklist.write_text("sk-top-secret-token-123\n", encoding="utf-8")
    monkeypatch.setattr("rightmodel.router_policy._blocklist_path", lambda: blocklist)

    jev_engine = next(e for e in DEFAULT_SYSTEM1_ENGINES if e.engine_id == "jev-1.13.0")
    dec = check_system1_taint(
        jev_engine,
        {TaintClass.PUBLIC},
        payload_text="please classify sk-top-secret-token-123 now",
    )
    assert dec.blocked is True
    assert dec.allowed is False

    router = System1Router(breaker=CircuitBreaker(path=tmp_path / "breaker.json"))
    called = False

    def dispatcher(_engine: System1Engine, _payload: dict) -> float:
        nonlocal called
        called = True
        return 0.9

    res = router.run_noul(
        taint_set={TaintClass.PUBLIC},
        payload_text="contains sk-top-secret-token-123",
        fallback=False,
        dispatcher=dispatcher,
        prefer_external=True,
    )
    assert called is False
    assert res.fell_back is True
    assert res.value is False


# --------------------------------------------------------------------------- routing & breaker


def test_cost_cascade_and_prefer_external(tmp_path: Path) -> None:
    router = System1Router(breaker=CircuitBreaker(path=tmp_path / "breaker.json"))

    default_dec = router.choose(
        System1TaskClass.NOUL.value,
        taint_set={TaintClass.PUBLIC},
    )
    assert default_dec.engine is not None
    assert default_dec.engine.locality == System1Locality.LOCAL_HEURISTIC
    assert default_dec.engine.cost_per_call_usd == 0.0

    external_dec = router.choose(
        System1TaskClass.NOUL.value,
        taint_set={TaintClass.PUBLIC},
        prefer_external=True,
    )
    assert external_dec.engine is not None
    assert external_dec.engine.engine_id == "jev-1.13.0"


def test_breaker_open_skips_engine_and_falls_back_cleanly(tmp_path: Path) -> None:
    breaker = CircuitBreaker(path=tmp_path / "breaker.json")
    breaker.record_failure("typesafe", kind="payment")
    router = System1Router(breaker=breaker)

    dec = router.choose(
        System1TaskClass.NOUL.value,
        taint_set={TaintClass.PUBLIC},
        prefer_external=True,
    )
    assert dec.engine is not None
    assert dec.engine.engine_id != "jev-1.13.0"
    assert "jev-1.13.0" in dec.rejected

    # Now open all candidate providers
    for prov in ("local", "self_hosted", "typesafe", "openai", "gemini"):
        breaker.record_failure(prov, kind="payment")

    dispatched = False

    def dispatcher(_engine: System1Engine, _payload: dict) -> float:
        nonlocal dispatched
        dispatched = True
        return 0.95

    noul_res = router.run_noul(
        taint_set={TaintClass.PUBLIC},
        fallback="deterministic-default",
        dispatcher=dispatcher,
        prefer_external=True,
    )
    assert dispatched is False
    assert noul_res.fell_back is True
    assert noul_res.value == "deterministic-default"

    choice_res = router.run_choice(
        options=["a", "b", "freeform"],
        taint_set={TaintClass.PUBLIC},
        fallback="freeform",
        dispatcher=dispatcher,
    )
    assert dispatched is False
    assert choice_res.fell_back is True
    assert choice_res.value == "freeform"

    score_res = router.run_score(
        items=["one", "two"],
        taint_set={TaintClass.PUBLIC},
        fallback=[("two", 0.9), ("one", 0.1)],
        dispatcher=dispatcher,
    )
    assert dispatched is False
    assert score_res.fell_back is True
    assert score_res.value == [("two", 0.9), ("one", 0.1)]


def test_dispatcher_exception_records_breaker_failure_and_falls_back(tmp_path: Path) -> None:
    breaker = CircuitBreaker(path=tmp_path / "breaker.json")
    router = System1Router(breaker=breaker)

    def boom(_engine: System1Engine, _payload: dict) -> float:
        raise RuntimeError("upstream 503")

    for _ in range(3):
        res = router.run_noul(
            taint_set={TaintClass.PUBLIC},
            fallback=NO_OPINION,
            dispatcher=boom,
            prefer_external=True,
        )
        assert res.fell_back is True
        assert res.value == NO_OPINION

    assert breaker.is_available("typesafe") is False


# --------------------------------------------------------------------------- primitives


def test_interpret_noul_uncertainty_band() -> None:
    assert DEFAULT_UNCERTAINTY_BAND == (0.30, 0.70)
    assert interpret_noul(0.71) is True
    assert interpret_noul(0.99) is True
    assert interpret_noul(0.29) is False
    assert interpret_noul(0.01) is False
    assert interpret_noul(0.30) == NO_OPINION
    assert interpret_noul(0.50) == NO_OPINION
    assert interpret_noul(0.70) == NO_OPINION
    assert interpret_noul(None) == NO_OPINION
    assert interpret_noul(-0.1) == NO_OPINION
    assert interpret_noul(1.1) == NO_OPINION


def test_validate_choice_options_escape_hatch() -> None:
    with pytest.raises(ValueError):
        validate_choice_options([])
    with pytest.raises(ValueError, match="escape hatch"):
        validate_choice_options(["funnel", "timeline"])

    assert validate_choice_options(["funnel", "timeline", "freeform"]) == [
        "funnel",
        "timeline",
        "freeform",
    ]
    assert validate_choice_options(["approve", "none"]) == ["approve", "none"]


def test_run_score_cap_local_fast_path_and_deadline(tmp_path: Path) -> None:
    assert MAX_SCORE_ITEMS == 200
    assert DEFAULT_BATCH_DEADLINE_S == 2.5

    router = System1Router(breaker=CircuitBreaker(path=tmp_path / "breaker.json"))
    items = [f"item-{i}" for i in range(250)]

    seen_items: list[str] = []

    def fast_local(batch: list[str]) -> list[tuple[str, float]]:
        seen_items.extend(batch)
        return [(item, 1.0) for item in batch]

    local_res = router.run_score(
        items=items,
        taint_set={TaintClass.PUBLIC},
        fallback=[],
        local_scorer=fast_local,
    )
    assert len(seen_items) == MAX_SCORE_ITEMS
    assert local_res.fell_back is False
    assert local_res.latency_ms < 20.0
    assert len(local_res.value) == MAX_SCORE_ITEMS

    def slow_dispatcher(_engine: System1Engine, payload: dict) -> float:
        time.sleep(0.25)
        return 0.8

    start = time.monotonic()
    timed_out = router.run_score(
        items=["alpha", "beta", "gamma"],
        taint_set={TaintClass.PUBLIC},
        fallback=[("gamma", 0.5)],
        dispatcher=slow_dispatcher,
        prefer_external=True,
        concurrency=2,
        deadline_s=0.05,
    )
    elapsed = time.monotonic() - start
    assert timed_out.fell_back is True
    assert timed_out.value == [("gamma", 0.5)]
    assert elapsed < 0.2


def test_regression_gate_thresholds() -> None:
    assert DEFAULT_POLICY_FLIP_LIMIT == 0.03
    assert DEFAULT_PARAPHRASE_FLIP_LIMIT == 0.05

    ok = evaluate_regression_gate(policy_flip_rate=0.03, paraphrase_flip_rate=0.05)
    assert ok.passed is True

    bad_policy = evaluate_regression_gate(policy_flip_rate=0.031, paraphrase_flip_rate=0.01)
    assert bad_policy.passed is False

    bad_para = evaluate_regression_gate(policy_flip_rate=0.01, paraphrase_flip_rate=0.051)
    assert bad_para.passed is False


# --------------------------------------------------------------------------- One-Second Boundary


def test_one_second_boundary_blocks_ledger_settlement_and_quality_judge(tmp_path: Path) -> None:
    ledger = RightModelLedger(path=tmp_path / "ledger.jsonl")

    with pytest.raises(ValueError, match="One-Second Boundary"):
        assert_ledger_settlement_allowed(
            task_class="system1_noul",
            verified=True,
        )

    with pytest.raises(ValueError, match="One-Second Boundary"):
        ledger.append(
            task_class="system1_noul",
            model="jev-1.13.0",
            outcome=Outcome.PASS.value,
            verified=True,
            cost_usd=0.00002,
        )

    with pytest.raises(ValueError, match="One-Second Boundary"):
        ledger.append(
            task_class="coding",
            model="claude-sonnet-4-6",
            outcome=Outcome.PASS.value,
            verified=True,
            cost_usd=0.01,
            reviewer="jev-1.13.0",
            review_kind="ai-peer",
        )

    with pytest.raises(ValueError, match="One-Second Boundary"):
        ledger.append(
            task_class="coding",
            model="claude-sonnet-4-6",
            outcome=Outcome.PASS.value,
            verified=True,
            cost_usd=0.01,
            reviewer="local-classifier",
            review_kind="system1",
        )

    # Unverified shadow telemetry rows remain permitted
    shadow_row = ledger.append(
        task_class="system1_noul",
        model="jev-1.13.0",
        outcome=Outcome.PASS.value,
        verified=False,
        cost_usd=0.00002,
        source="shadow",
    )
    assert shadow_row.verified is False

    # Normal generative rows verified by a System-2 model or human still work
    normal_row = ledger.append(
        task_class="coding",
        model="claude-sonnet-4-6",
        outcome=Outcome.PASS.value,
        verified=True,
        cost_usd=0.01,
        reviewer="gpt-5.4-mini",
        review_kind="ai-peer",
    )
    assert normal_row.verified is True

    assert (
        is_independently_reviewed(
            author="claude-sonnet-4-6",
            reviewer="jev-1.13.0",
            review_kind="ai-peer",
        )
        is False
    )
    assert (
        is_independently_reviewed(
            author="claude-sonnet-4-6",
            reviewer="custom-sys1",
            review_kind="system1",
        )
        is False
    )

    with pytest.raises(ValueError, match="One-Second Boundary"):
        rightmodel_quality.judge(
            "coding",
            "write foo",
            "def foo(): pass",
            judge_model="jev-1.13.0",
            producer_model="claude-sonnet-4-6",
        )
