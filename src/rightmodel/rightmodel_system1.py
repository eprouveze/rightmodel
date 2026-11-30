"""RightModel System-1 decision lane — sub-second triage, choice, and ranking.

Complements the 10 generative `TaskClass` routes with typed System-1 primitives
(`system1_noul`, `system1_choice`, `system1_score`) governed by:

1. Pre-call taint enforcement (deny-by-default; `AUTH_SECRETS` blocked everywhere).
2. Circuit-breaker fail-neutral execution (returns deterministic caller fallback).
3. Bounded scoring caps (`MAX_SCORE_ITEMS = 200`, hard batch deadline).
4. The One-Second Boundary: System-1 models cannot settle outcome-ledger claims
   as verified verifiers/judges; only deterministic checks, System-2, or HITL may.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from enum import Enum
import math
import time
from typing import Any, Callable, Iterable, Sequence

from .action_receipt import TaintClass
from .circuit_breaker import CircuitBreaker
from .rightmodel_types import (
    SYSTEM1_TASK_CLASSES,
    System1TaskClass,
    is_system1_model,
    is_system1_task_class,
)
from .router_policy import (
    Decision,
    check as router_policy_check,
    get_run_taints,
    secrets_blocklist_check,
)

NO_OPINION = "NO_OPINION"
DEFAULT_UNCERTAINTY_BAND: tuple[float, float] = (0.30, 0.70)
MAX_SCORE_ITEMS: int = 200
DEFAULT_SCORE_CONCURRENCY: int = 10
DEFAULT_BATCH_DEADLINE_S: float = 2.5
DEFAULT_POLICY_FLIP_LIMIT: float = 0.03
DEFAULT_PARAPHRASE_FLIP_LIMIT: float = 0.05

EXTERNAL_SYSTEM1_DEFAULT_TAINTS: frozenset[TaintClass] = frozenset(
    {
        TaintClass.PUBLIC,
        TaintClass.INTERNAL,
        TaintClass.PRIVATE_REPO_CODE,
    }
)


class System1Locality(str, Enum):
    """Deployment locality for a System-1 decision engine."""

    LOCAL_HEURISTIC = "local_heuristic"
    SELF_HOSTED = "self_hosted"
    ZDR = "zdr"
    EXTERNAL = "external"


@dataclass(frozen=True)
class System1Engine:
    """Registered System-1 classifier, reranker, or local heuristic."""

    engine_id: str
    provider: str
    locality: System1Locality
    cost_per_call_usd: float
    allowed_taints: frozenset[TaintClass]
    supported_classes: tuple[str, ...] = SYSTEM1_TASK_CLASSES

    def __post_init__(self) -> None:
        if TaintClass.AUTH_SECRETS in self.allowed_taints:
            raise ValueError(
                f"AUTH_SECRETS cannot be allowlisted on System-1 engine {self.engine_id!r}"
            )


DEFAULT_SYSTEM1_ENGINES: tuple[System1Engine, ...] = (
    System1Engine(
        engine_id="local-heuristic",
        provider="local",
        locality=System1Locality.LOCAL_HEURISTIC,
        cost_per_call_usd=0.0,
        allowed_taints=frozenset(
            {
                TaintClass.PUBLIC,
                TaintClass.INTERNAL,
                TaintClass.PRIVATE_REPO_CODE,
                TaintClass.UNPUBLISHED_STRATEGY,
            }
        ),
    ),
    System1Engine(
        engine_id="self-hosted-rerank",
        provider="self_hosted",
        locality=System1Locality.SELF_HOSTED,
        cost_per_call_usd=0.000005,
        allowed_taints=frozenset(
            {
                TaintClass.PUBLIC,
                TaintClass.INTERNAL,
                TaintClass.PRIVATE_REPO_CODE,
                TaintClass.UNPUBLISHED_STRATEGY,
            }
        ),
    ),
    System1Engine(
        engine_id="jev-1.13.0",
        provider="typesafe",
        locality=System1Locality.EXTERNAL,
        cost_per_call_usd=0.00002,
        allowed_taints=EXTERNAL_SYSTEM1_DEFAULT_TAINTS,
    ),
    System1Engine(
        engine_id="gpt-5.4-nano",
        provider="openai",
        locality=System1Locality.EXTERNAL,
        cost_per_call_usd=0.00008,
        allowed_taints=EXTERNAL_SYSTEM1_DEFAULT_TAINTS,
    ),
    System1Engine(
        engine_id="gemini-2.5-flash",
        provider="gemini",
        locality=System1Locality.EXTERNAL,
        cost_per_call_usd=0.00010,
        allowed_taints=EXTERNAL_SYSTEM1_DEFAULT_TAINTS,
    ),
)


@dataclass(frozen=True)
class System1RouteDecision:
    """Routing decision for one System-1 call."""

    engine: System1Engine | None
    task_class: str
    reason: str
    rejected: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class System1Result:
    """Result returned by System1Router execution helpers (always fail-neutral)."""

    value: Any
    engine_id: str | None
    fell_back: bool
    reason: str
    latency_ms: float
    raw_probability: float | None = None


@dataclass(frozen=True)
class RegressionGateResult:
    """Golden-set stability check outcome for a System-1 engine bump."""

    passed: bool
    policy_flip_rate: float
    paraphrase_flip_rate: float
    reason: str


def check_system1_taint(
    engine: System1Engine,
    taint_set: Iterable[TaintClass | str] | None,
    *,
    run_id: str | None = None,
    payload_text: str = "",
) -> Decision:
    """Pre-call taint gate for System-1 engines (deny by default).

    `AUTH_SECRETS` and blocklisted literal secrets are blocked unconditionally
    for all localities (including local heuristic, self-hosted, and ZDR).
    Unknown or sensitive taints not explicitly cleared on `engine.allowed_taints`
    are denied; EXTERNAL engines are additionally capped by
    `EXTERNAL_SYSTEM1_DEFAULT_TAINTS` and `router_policy.check()`.
    """
    raw_taints: list[TaintClass | str] = list(taint_set or ())
    if run_id is not None:
        raw_taints.extend(get_run_taints(run_id))

    normalized: set[TaintClass] = set()
    unknown: list[str] = []
    for item in raw_taints:
        if isinstance(item, TaintClass):
            normalized.add(item)
        else:
            try:
                normalized.add(TaintClass(str(item)))
            except ValueError:
                unknown.append(str(item))

    if TaintClass.AUTH_SECRETS in normalized:
        return Decision(
            allowed=False,
            blocked=True,
            block_reason=(
                "auth_secrets in taint set — unconditionally blocked across all System-1 engines"
            ),
            requires_zero_retention=False,
        )

    if unknown:
        return Decision(
            allowed=False,
            blocked=True,
            block_reason=f"unknown taint(s) denied by default: {', '.join(sorted(set(unknown)))}",
            requires_zero_retention=False,
        )

    if payload_text and secrets_blocklist_check(payload_text):
        return Decision(
            allowed=False,
            blocked=True,
            block_reason="payload matched literal secrets blocklist — call blocked",
            requires_zero_retention=False,
        )

    permitted = frozenset(engine.allowed_taints)
    if engine.locality == System1Locality.EXTERNAL:
        permitted &= EXTERNAL_SYSTEM1_DEFAULT_TAINTS
        policy_decision = router_policy_check(engine.engine_id, normalized, run_id=run_id)
        if policy_decision.blocked:
            return policy_decision

    disallowed = normalized - permitted
    if disallowed:
        names = ", ".join(sorted(t.value for t in disallowed))
        return Decision(
            allowed=False,
            blocked=True,
            block_reason=(
                f"engine={engine.engine_id} ({engine.locality.value}) denied for taint(s): {names}"
            ),
            requires_zero_retention=engine.locality == System1Locality.ZDR,
        )

    return Decision(
        allowed=True,
        blocked=False,
        block_reason=None,
        requires_zero_retention=engine.locality == System1Locality.ZDR,
    )


def interpret_noul(
    probability: float | None,
    *,
    band: tuple[float, float] = DEFAULT_UNCERTAINTY_BAND,
) -> bool | str:
    """Convert `[0..1]` Noul probability to True / False / NO_OPINION."""
    if probability is None or not isinstance(probability, (int, float)):
        return NO_OPINION
    if math.isnan(probability) or probability < 0.0 or probability > 1.0:
        return NO_OPINION
    low, high = band
    if probability < low:
        return False
    if probability > high:
        return True
    return NO_OPINION


def validate_choice_options(options: Sequence[str]) -> list[str]:
    """Validate bounded choice options include a mandatory escape hatch."""
    cleaned = [str(opt).strip() for opt in options if str(opt).strip()]
    if not cleaned:
        raise ValueError("system1_choice requires non-empty options with an escape hatch")
    lowered = {opt.lower() for opt in cleaned}
    if "freeform" not in lowered and "none" not in lowered:
        raise ValueError(
            "system1_choice options must include a mandatory escape hatch ('freeform' or 'none')"
        )
    return cleaned


def evaluate_regression_gate(
    *,
    policy_flip_rate: float,
    paraphrase_flip_rate: float,
    max_policy_flip_rate: float = DEFAULT_POLICY_FLIP_LIMIT,
    max_paraphrase_flip_rate: float = DEFAULT_PARAPHRASE_FLIP_LIMIT,
) -> RegressionGateResult:
    """Check whether a System-1 model update stays within golden-set drift limits."""
    failures: list[str] = []
    if policy_flip_rate > max_policy_flip_rate:
        failures.append(
            f"policy_flip_rate={policy_flip_rate:.4f} > {max_policy_flip_rate:.4f}"
        )
    if paraphrase_flip_rate > max_paraphrase_flip_rate:
        failures.append(
            f"paraphrase_flip_rate={paraphrase_flip_rate:.4f} > {max_paraphrase_flip_rate:.4f}"
        )
    passed = not failures
    reason = "passed" if passed else "; ".join(failures)
    return RegressionGateResult(
        passed=passed,
        policy_flip_rate=policy_flip_rate,
        paraphrase_flip_rate=paraphrase_flip_rate,
        reason=reason,
    )


def assert_ledger_settlement_allowed(
    *,
    task_class: str,
    verified: bool,
    reviewer: str = "",
    review_kind: str = "none",
) -> None:
    """Enforce the One-Second Boundary against settling ledger claims via System-1."""
    if not verified:
        return
    if is_system1_task_class(task_class):
        raise ValueError(
            f"One-Second Boundary: task_class={task_class!r} cannot record verified=True; "
            "only deterministic checks, System-2 reviewers, or humans may settle outcome claims"
        )
    if review_kind.strip().lower() == "system1" or is_system1_model(reviewer):
        raise ValueError(
            f"One-Second Boundary: reviewer={reviewer or review_kind!r} is a System-1 engine and "
            "cannot settle verified outcome-ledger rows"
        )


def _locality_rank(locality: System1Locality) -> int:
    order = {
        System1Locality.LOCAL_HEURISTIC: 0,
        System1Locality.SELF_HOSTED: 1,
        System1Locality.ZDR: 2,
        System1Locality.EXTERNAL: 3,
    }
    return order.get(locality, 99)


class System1Router:
    """Router and fail-neutral execution wrapper for sub-second System-1 tasks."""

    def __init__(
        self,
        *,
        engines: Sequence[System1Engine] = DEFAULT_SYSTEM1_ENGINES,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.engines = tuple(engines)
        self.breaker = breaker or CircuitBreaker()

    def choose(
        self,
        task_class: str,
        *,
        taint_set: Iterable[TaintClass | str] | None,
        run_id: str | None = None,
        payload_text: str = "",
        prefer_external: bool = False,
    ) -> System1RouteDecision:
        """Select cheapest taint-clean, breaker-available System-1 engine."""
        if not is_system1_task_class(task_class):
            raise ValueError(f"Unsupported System-1 task_class: {task_class!r}")

        rejected: dict[str, str] = {}
        survivors: list[System1Engine] = []

        for engine in self.engines:
            if task_class not in engine.supported_classes:
                rejected[engine.engine_id] = f"unsupported class {task_class}"
                continue
            if prefer_external and engine.locality in (
                System1Locality.LOCAL_HEURISTIC,
                System1Locality.SELF_HOSTED,
            ):
                rejected[engine.engine_id] = "skipped: prefer_external=True"
                continue
            decision = check_system1_taint(
                engine, taint_set, run_id=run_id, payload_text=payload_text
            )
            if decision.blocked:
                rejected[engine.engine_id] = f"taint: {decision.block_reason}"
                continue
            if not self.breaker.is_available(engine.provider):
                rejected[engine.engine_id] = f"breaker: provider {engine.provider} open"
                continue
            survivors.append(engine)

        if not survivors:
            return System1RouteDecision(
                engine=None,
                task_class=task_class,
                reason="no taint-clean, available System-1 engine",
                rejected=rejected,
            )

        chosen = min(
            survivors,
            key=lambda e: (e.cost_per_call_usd, _locality_rank(e.locality), e.engine_id),
        )
        return System1RouteDecision(
            engine=chosen,
            task_class=task_class,
            reason=(
                f"system1 cascade pick {chosen.engine_id} "
                f"(locality={chosen.locality.value}, cost=${chosen.cost_per_call_usd:.6f})"
            ),
            rejected=rejected,
        )

    def run_noul(
        self,
        *,
        taint_set: Iterable[TaintClass | str] | None,
        fallback: Any,
        dispatcher: Callable[[System1Engine, dict[str, Any]], float | None] | None = None,
        payload: dict[str, Any] | None = None,
        payload_text: str = "",
        run_id: str | None = None,
        prefer_external: bool = False,
        uncertainty_band: tuple[float, float] = DEFAULT_UNCERTAINTY_BAND,
    ) -> System1Result:
        """Execute binary Noul classification, falling back neutrally on block or error."""
        started = time.monotonic()
        decision = self.choose(
            System1TaskClass.NOUL.value,
            taint_set=taint_set,
            run_id=run_id,
            payload_text=payload_text,
            prefer_external=prefer_external,
        )
        if decision.engine is None or dispatcher is None:
            return System1Result(
                value=fallback,
                engine_id=None,
                fell_back=True,
                reason=decision.reason if decision.engine is None else "no dispatcher provided",
                latency_ms=(time.monotonic() - started) * 1000.0,
            )
        engine = decision.engine
        try:
            prob = dispatcher(engine, dict(payload or {}))
            verdict = interpret_noul(prob, band=uncertainty_band)
            self.breaker.record_success(engine.provider)
            return System1Result(
                value=verdict,
                engine_id=engine.engine_id,
                fell_back=False,
                reason="ok",
                latency_ms=(time.monotonic() - started) * 1000.0,
                raw_probability=prob if isinstance(prob, (int, float)) else None,
            )
        except Exception as exc:  # fail-neutral: record breaker failure and return fallback
            self.breaker.record_failure(engine.provider, kind="error")
            return System1Result(
                value=fallback,
                engine_id=engine.engine_id,
                fell_back=True,
                reason=f"fail-neutral fallback after error: {type(exc).__name__}",
                latency_ms=(time.monotonic() - started) * 1000.0,
            )

    def run_choice(
        self,
        *,
        options: Sequence[str],
        taint_set: Iterable[TaintClass | str] | None,
        fallback: str,
        dispatcher: Callable[[System1Engine, dict[str, Any]], str | None] | None = None,
        payload: dict[str, Any] | None = None,
        payload_text: str = "",
        run_id: str | None = None,
        prefer_external: bool = False,
    ) -> System1Result:
        """Execute bounded categorical choice with mandatory escape hatch."""
        started = time.monotonic()
        valid_options = validate_choice_options(options)
        decision = self.choose(
            System1TaskClass.CHOICE.value,
            taint_set=taint_set,
            run_id=run_id,
            payload_text=payload_text,
            prefer_external=prefer_external,
        )
        if decision.engine is None or dispatcher is None:
            return System1Result(
                value=fallback,
                engine_id=None,
                fell_back=True,
                reason=decision.reason if decision.engine is None else "no dispatcher provided",
                latency_ms=(time.monotonic() - started) * 1000.0,
            )
        engine = decision.engine
        call_payload = dict(payload or {})
        call_payload.setdefault("options", valid_options)
        try:
            picked = dispatcher(engine, call_payload)
            if picked not in valid_options:
                self.breaker.record_failure(engine.provider, kind="error")
                return System1Result(
                    value=fallback,
                    engine_id=engine.engine_id,
                    fell_back=True,
                    reason="invalid choice outside options — fell back",
                    latency_ms=(time.monotonic() - started) * 1000.0,
                )
            self.breaker.record_success(engine.provider)
            return System1Result(
                value=picked,
                engine_id=engine.engine_id,
                fell_back=False,
                reason="ok",
                latency_ms=(time.monotonic() - started) * 1000.0,
            )
        except Exception as exc:
            self.breaker.record_failure(engine.provider, kind="error")
            return System1Result(
                value=fallback,
                engine_id=engine.engine_id,
                fell_back=True,
                reason=f"fail-neutral fallback after error: {type(exc).__name__}",
                latency_ms=(time.monotonic() - started) * 1000.0,
            )

    def run_score(
        self,
        *,
        items: Sequence[Any],
        taint_set: Iterable[TaintClass | str] | None,
        fallback: Any,
        local_scorer: Callable[[list[Any]], list[tuple[Any, float]]] | None = None,
        dispatcher: Callable[[System1Engine, dict[str, Any]], float] | None = None,
        payload_text: str = "",
        run_id: str | None = None,
        prefer_external: bool = False,
        max_items: int = MAX_SCORE_ITEMS,
        concurrency: int = DEFAULT_SCORE_CONCURRENCY,
        deadline_s: float = DEFAULT_BATCH_DEADLINE_S,
    ) -> System1Result:
        """Score up to `MAX_SCORE_ITEMS` items with local fast-path or bounded batch deadline."""
        started = time.monotonic()
        bounded_items = list(items[: min(max_items, MAX_SCORE_ITEMS)])

        decision = self.choose(
            System1TaskClass.SCORE.value,
            taint_set=taint_set,
            run_id=run_id,
            payload_text=payload_text,
            prefer_external=prefer_external,
        )
        if decision.engine is None:
            return System1Result(
                value=fallback,
                engine_id=None,
                fell_back=True,
                reason=decision.reason,
                latency_ms=(time.monotonic() - started) * 1000.0,
            )

        engine = decision.engine
        if (
            local_scorer is not None
            and engine.locality == System1Locality.LOCAL_HEURISTIC
            and not prefer_external
        ):
            try:
                scored = local_scorer(bounded_items)
                return System1Result(
                    value=scored,
                    engine_id=engine.engine_id,
                    fell_back=False,
                    reason="local-fast-path",
                    latency_ms=(time.monotonic() - started) * 1000.0,
                )
            except Exception as exc:
                return System1Result(
                    value=fallback,
                    engine_id=engine.engine_id,
                    fell_back=True,
                    reason=f"local-fast-path error: {type(exc).__name__}",
                    latency_ms=(time.monotonic() - started) * 1000.0,
                )

        if dispatcher is None or not bounded_items:
            return System1Result(
                value=fallback,
                engine_id=engine.engine_id if bounded_items else None,
                fell_back=True,
                reason="no dispatcher or empty item set",
                latency_ms=(time.monotonic() - started) * 1000.0,
            )

        workers = max(1, min(concurrency, DEFAULT_SCORE_CONCURRENCY, len(bounded_items)))
        executor = ThreadPoolExecutor(max_workers=workers)
        try:
            future_to_item = {
                executor.submit(dispatcher, engine, {"item": item}): item
                for item in bounded_items
            }
            pending = set(future_to_item.keys())
            results: list[tuple[Any, float]] = []
            deadline_at = started + max(0.001, deadline_s)
            while pending:
                remaining = deadline_at - time.monotonic()
                if remaining <= 0:
                    executor.shutdown(wait=False, cancel_futures=True)
                    self.breaker.record_failure(engine.provider, kind="error")
                    return System1Result(
                        value=fallback,
                        engine_id=engine.engine_id,
                        fell_back=True,
                        reason=f"batch deadline {deadline_s:.2f}s exceeded — fail-neutral fallback",
                        latency_ms=(time.monotonic() - started) * 1000.0,
                    )
                done, pending = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
                if not done:
                    executor.shutdown(wait=False, cancel_futures=True)
                    self.breaker.record_failure(engine.provider, kind="error")
                    return System1Result(
                        value=fallback,
                        engine_id=engine.engine_id,
                        fell_back=True,
                        reason=f"batch deadline {deadline_s:.2f}s exceeded — fail-neutral fallback",
                        latency_ms=(time.monotonic() - started) * 1000.0,
                    )
                for fut in done:
                    results.append((future_to_item[fut], float(fut.result())))

            self.breaker.record_success(engine.provider)
            results.sort(key=lambda pair: pair[1], reverse=True)
            return System1Result(
                value=results,
                engine_id=engine.engine_id,
                fell_back=False,
                reason="ok",
                latency_ms=(time.monotonic() - started) * 1000.0,
            )
        except Exception as exc:
            executor.shutdown(wait=False, cancel_futures=True)
            self.breaker.record_failure(engine.provider, kind="error")
            return System1Result(
                value=fallback,
                engine_id=engine.engine_id,
                fell_back=True,
                reason=f"fail-neutral fallback after error: {type(exc).__name__}",
                latency_ms=(time.monotonic() - started) * 1000.0,
            )
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
