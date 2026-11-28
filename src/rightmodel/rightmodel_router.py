"""RightModel router — the lexicographic cascade orchestrator (Module 5).

THE public entry point of the routing substrate. Given a task class + taint set
+ candidate models, choose a model via the constraints-first cascade:

    1. taint     — reuse router_policy.check(); drop blocked candidates.
    2. breaker   — drop providers whose circuit breaker is unavailable (OPEN).
    3. capability-bar — drop candidates whose matrix μ < class min_bar; SAFETY:
       if the bar empties the survivor set, keep the single highest-μ survivor.
    4. selection — with prob explore_rate (and a COLD/high-σ survivor exists)
       pick the highest-σ survivor (exploration); else cost-min, with a bounded
       quality-premium: a pricier SETTLED survivor whose μ exceeds the cost-min
       pick's μ by >15 is preferred.

Determinism for tests: a local `random.Random(rng_seed)` drives the exploration
coin flip and tie-breaks. Default deps are constructed lazily against the
host-local ledger/breaker under ~/.business-agent/rightmodel/.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import rightmodel_harness as rm_harness
from .action_receipt import TaintClass
from .circuit_breaker import CircuitBreaker
from .model_prices import CANDIDATES, blended_cost
from .rightmodel_ledger import RightModelLedger
from .rightmodel_matrix import CapabilityMatrix
from .rightmodel_types import CellState, Outcome
from .rightmodel_availability import get_provider_availability
from .router_policy import Provider, is_independent_family, model_to_provider
from .router_policy import check as taint_check
from .stakes_score import StakesDecision, append_stakes_decision

_QUALITY_PREMIUM_MU = 15.0
_HIGH_SIGMA = 12.0
_UCB_K = 1.0  # exploration coefficient: cold cells judged on mu + k*sigma (P2)

FUSION_MODEL = "council:budget-trio"


def _subscription_row(snapshot: dict, model: str) -> dict:
    provider = {"claude": "anthropic", "gemini": "google"}.get(
        model_to_provider(model).value, model_to_provider(model).value)
    rows = [r for r in snapshot.get("accounts", []) if r.get("kind") == "subscription"
            and r.get("provider") == provider
            and (provider != "google" or r.get("account", "").startswith("agy:gemini"))]
    live = [r for r in rows if r.get("stamped_by") == "live"]
    return next(iter(live or rows), {})


def _reset_ts(window: dict) -> float | None:
    try:
        return datetime.fromisoformat(window["resets_at"].replace("Z", "+00:00")).timestamp()
    except (KeyError, AttributeError, ValueError, TypeError):
        return None


def _window_hours(name) -> float:
    """'5h' -> 5, '7d' / '7d-fable' -> 168, 'monthly*' -> 720; unparseable -> 0."""
    m = re.match(r"(\d+(?:\.\d+)?)\s*([hd])", str(name or ""))
    if m:
        return float(m.group(1)) * (24 if m.group(2) == "d" else 1)
    return 720.0 if str(name or "").startswith("month") else 0.0


def binding_window(snapshot: dict, model: str) -> tuple[float, str | None, float | None]:
    """(reset epoch, window name, used_pct) of the window that binds the model's subscription:
    its longest measured window, i.e. the plan's allowance (longest duration; equal duration ->
    higher used_pct). Unspent capacity in a shorter window is not lost while the allowance has
    headroom, so the allowance's reset is when unspent quota is lost. Not "highest used_pct":
    on 2026-11-26 agy read 5h 3.1% / 7d 3.0%, and that 0.1-point gap made a 4-hour 5h reset
    outrank Codex's weekly reset. Unknown reset -> inf (ranks last)."""
    now = datetime.now(timezone.utc).timestamp()
    best = None
    for w in _subscription_row(snapshot, model).get("windows", []):
        if w.get("used_pct") is None:
            continue
        reset = _reset_ts(w)
        if reset is not None and reset <= now:
            continue  # the reading no longer describes the window
        key = (_window_hours(w.get("name")), float(w["used_pct"]))
        if best is None or key > best[0]:
            best = (key, reset, w.get("name"), float(w["used_pct"]))
    if best is None:
        return float("inf"), None, None
    return (best[1] if best[1] is not None else float("inf")), best[2], best[3]


NEAR_EXHAUSTED_PCT = 98.0


def near_exhausted(snapshot: dict, model: str) -> bool:
    """True when any current measured window of the model's subscription is at or past the
    ceiling. Such a plan is still 'use', but it can win a card and run out mid-task, so it
    must not be treated as free."""
    now = datetime.now(timezone.utc).timestamp()
    for w in _subscription_row(snapshot, model).get("windows", []):
        if w.get("used_pct") is None:
            continue
        reset = _reset_ts(w)
        if reset is not None and reset <= now:
            continue  # the reading no longer describes the window
        if float(w["used_pct"]) >= NEAR_EXHAUSTED_PCT:
            return True
    return False


def subscription_quota(snapshot: dict, model: str) -> tuple[str, float]:
    """Sensor verdict and earliest unspent reset; never infer availability from absence.

    Only the BINDING window (longest duration; several windows of that length, e.g. 7d and
    7d-fable, are all binding) can make a plan unknown when it is unmeasured or its reset has
    passed. A shorter window whose reset passed has just refilled to ~0%: headroom, not
    ignorance. Any current window at 100% still makes the plan ``avoid``; a row the sensor
    marked ``avoid`` stays ``avoid``."""
    row = _subscription_row(snapshot, model)
    verdict = row.get("verdict", "unknown")
    windows = row.get("windows", [])
    longest = max((_window_hours(w.get("name")) for w in windows), default=None)
    now = datetime.now(timezone.utc).timestamp()
    resets = []
    for w in windows:
        reset = _reset_ts(w)
        expired = reset is not None and reset <= now
        binding = _window_hours(w.get("name")) == longest
        if w.get("used_pct") is None or expired:
            if binding and verdict != "avoid":
                verdict = "unknown"
            continue
        if w["used_pct"] >= 100:
            return "avoid", float("inf")
        if reset is not None:
            resets.append(reset)
    return verdict, min(resets, default=float("inf"))


def _harness_value(model: str, execution_mode: str) -> str | None:
    """The harness string for the chosen (model, execution_mode), or None."""
    harness = rm_harness.harness_for(model, execution_mode)
    return harness.value if harness is not None else None


@dataclass
class RouteDecision:
    """Outcome of one cascade run — the chosen model plus a full audit trace."""

    model: str | None
    task_class: str
    reason: str
    exploration: bool = False
    rejected: dict[str, str] = field(default_factory=dict)
    candidates_considered: list[str] = field(default_factory=list)
    execution_mode: str = "completion"
    harness: str | None = None  # the (model × harness) pairing chosen to run the task
    role: str = "executor"  # executor | evaluator | designer
    ranking: list[dict] = field(default_factory=list)  # flat_rate_equal only: qualified, best first


class RightModelRouter:
    """Lexicographic-cascade model router over the capability matrix + breaker."""

    def __init__(
        self,
        ledger: RightModelLedger | None = None,
        matrix: CapabilityMatrix | None = None,
        breaker: CircuitBreaker | None = None,
        explore_rate: float = 0.10,
        rng_seed: int | None = None,
    ) -> None:
        self.ledger = ledger if ledger is not None else RightModelLedger()
        self.matrix = matrix if matrix is not None else CapabilityMatrix(self.ledger)
        self.breaker = breaker if breaker is not None else CircuitBreaker()
        self.explore_rate = explore_rate
        self._rng = random.Random(rng_seed)

    def _emit_stakes_decision(
        self, run_id: str | None, stakes_in: str | None, action: str, resolved_stakes: str
    ) -> None:
        append_stakes_decision(
            StakesDecision(
                ts=datetime.now(timezone.utc).isoformat(),
                kind="route",
                card_id=None,
                run_id=run_id,
                stakes_in=stakes_in,
                score=None,
                signals={},
                action=action,
                near_threshold=False,
                resolved_stakes=resolved_stakes,
            )
        )

    @staticmethod
    def _bar_score(cell) -> float:
        """P2: optimistic bar score — a COLD cell is judged on mu + k*sigma so high
        variance ("we don't know yet") gets the benefit of the doubt; a settled cell
        (tiny sigma) is judged on its point estimate alone, unchanged from before."""
        if cell.state == CellState.COLD.value:
            return cell.mu + _UCB_K * cell.sigma
        return cell.mu

    def choose(
        self,
        *,
        task_class: str,
        taint_set: set[TaintClass],
        candidates: list[str] | None = None,
        run_id: str | None = None,
        lang: str = "en",
        execution_mode: str = "completion",
        stakes: str | None = None,
        role: str = "executor",
        exclude_family: str | None = None,
        executor_model: str | None = None,
        quota_snapshot: dict | None = None,
        flat_rate_equal: bool = False,
    ) -> RouteDecision:
        """Run the cascade and return a RouteDecision (model=None if none survive).

        ``flat_rate_equal`` (fleet policy only; needs ``quota_snapshot``): a candidate whose
        subscription row is a measured ``use`` has marginal cost 0 (those tokens are already
        paid for and are lost at reset), so such candidates tie on cost and are ordered by the
        soonest reset of their binding window (``binding_window``): use it or lose it.

        ``execution_mode`` (``completion`` | ``agentic`` | ``skill:<name>`` |
        ``script:<path>``) adds an eligibility stage: a candidate survives only if
        a wired (model × harness) pairing provides the required capability. For the
        default ``completion`` mode every candidate is eligible, so the stage is a
        no-op and routing is unchanged. ``script:`` needs no LLM — the caller should
        short-circuit before routing (the consumer does).

        ``role`` (``executor`` | ``evaluator`` | ``designer``) adds role-separation
        constraints. When ``role == "evaluator"`` and an excluded family is provided
        (via ``exclude_family`` or inferred from ``executor_model``), candidates sharing
        that provider/family are rejected to prevent self-preference bias.
        """
        cands = list(candidates) if candidates is not None else list(CANDIDATES.get(task_class, []))
        if not flat_rate_equal:
            # Every quota-snapshot behaviour below is fleet-only: without the flag the router
            # routes exactly as before the parameter existed (blended_cost loads its own snapshot).
            quota_snapshot = None
        flat = quota_snapshot is not None
        quota = {m: subscription_quota(quota_snapshot, m) for m in cands} if flat else {}
        rejected: dict[str, str] = {}
        resolved_stakes = stakes if stakes is not None else "low"

        # Resolve cross-family exclusion for evaluator role
        family_to_exclude: str | None = None
        if exclude_family:
            family_to_exclude = exclude_family.lower()
        elif executor_model:
            family_to_exclude = model_to_provider(executor_model).value.lower()

        # Stage 0 — stakes short-circuit. High-stakes callers escalate to the
        # fusion panel, BUT taint still governs external fan-out: if the taint set
        # forbids the external panel (e.g. AUTH_SECRETS, host-local only), fall
        # through to the normal in-house cost-min cascade.
        if resolved_stakes == "high" and not taint_check(FUSION_MODEL, taint_set, run_id).blocked:
            self._emit_stakes_decision(run_id, stakes, "escalated", resolved_stakes)
            return RouteDecision(
                model=FUSION_MODEL,
                task_class=task_class,
                reason="stakes-escalation",
                candidates_considered=cands,
                execution_mode=execution_mode,
                role=role,
            )

        # Stage 0.5 — cross-family role constraint (evaluator must not share family with executor).
        if family_to_exclude:
            filtered_cands = []
            for model in cands:
                prov = model_to_provider(model).value.lower()
                if not is_independent_family(prov, family_to_exclude):
                    if family_to_exclude == Provider.AGGREGATOR.value:
                        rejected[model] = "cross-family: executor is aggregator (independence not established)"
                    elif prov == Provider.AGGREGATOR.value:
                        rejected[model] = "cross-family: candidate is aggregator (independence not established)"
                    else:
                        rejected[model] = f"cross-family: excluded family {family_to_exclude}"
                else:
                    filtered_cands.append(model)
            if not filtered_cands:
                self._emit_stakes_decision(run_id, stakes, "cost-min", resolved_stakes)
                return RouteDecision(
                    model=None,
                    task_class=task_class,
                    reason=f"no candidate survived cross-family exclusion of {family_to_exclude}",
                    rejected=rejected,
                    candidates_considered=cands,
                    execution_mode=execution_mode,
                    role=role,
                )
            cands_to_check = filtered_cands
        else:
            cands_to_check = cands

        # Stage 1 — taint.
        survivors = []
        for model in cands_to_check:
            decision = taint_check(model, taint_set, run_id)
            if decision.blocked:
                rejected[model] = f"taint: {decision.block_reason}"
            else:
                survivors.append(model)
        if not survivors:
            self._emit_stakes_decision(run_id, stakes, "cost-min", resolved_stakes)
            return RouteDecision(
                model=None,
                task_class=task_class,
                reason="no candidate survived the taint stage",
                rejected=rejected,
                candidates_considered=cands,
                role=role,
            )

        # Stage 2 — breaker & declared quota availability feed.
        avail = []
        for model in survivors:
            provider = model_to_provider(model).value
            avail_feed = get_provider_availability(provider)
            if not self.breaker.is_available(provider):
                rejected[model] = f"breaker: provider {provider} unavailable"
            elif avail_feed.get("status") == "exhausted_until":
                until = avail_feed.get("until", "window_reset")
                rejected[model] = f"quota-feed: provider {provider} exhausted_until {until}"
            elif quota.get(model, (None,))[0] == "avoid":
                rejected[model] = "quota-snapshot: avoid"
            else:
                avail.append(model)
        if not avail:
            self._emit_stakes_decision(run_id, stakes, "cost-min", resolved_stakes)
            return RouteDecision(
                model=None,
                task_class=task_class,
                reason="all taint-clean candidates have an open circuit breaker",
                rejected=rejected,
                candidates_considered=cands,
                execution_mode=execution_mode,
                role=role,
            )

        # Stage 3 — execution-mode eligibility. Drop candidates with no wired
        # (model × harness) pairing for the requested mode. No-op for completion.
        eligible = []
        for model in avail:
            if rm_harness.eligible(model, execution_mode):
                eligible.append(model)
            else:
                rejected[model] = f"execution-mode: no harness for {execution_mode}"
        if not eligible:
            self._emit_stakes_decision(run_id, stakes, "cost-min", resolved_stakes)
            return RouteDecision(
                model=None,
                task_class=task_class,
                reason=f"no candidate has a harness providing execution_mode={execution_mode}",
                rejected=rejected,
                candidates_considered=cands,
                execution_mode=execution_mode,
                role=role,
            )
        avail = eligible

        # Stage 4 — capability bar (with safety floor).
        bar = self.matrix.min_bar(task_class)
        cells = {m: self.matrix.cell(task_class, m) for m in avail}
        # P2: sigma-aware bar. A COLD cell is judged on an optimistic upper-confidence
        # bound (mu + k*sigma) so "we don't know yet" isn't a death sentence — a single
        # lost early duel can tip a cold cell under the bar, and without this it never
        # earns the data to recover. Settled cells (tiny sigma) are effectively unchanged.
        above = [m for m in avail if self._bar_score(cells[m]) >= bar]
        if flat:
            # Fleet: among candidates that pass the bar, a measured `use` plan beats an
            # unmeasured one. Applied after the bar, so an unknown plan that passes is still
            # chosen when no measured plan does.
            # A near-exhausted plan (a window >= NEAR_EXHAUSTED_PCT) is not measured headroom.
            known = [m for m in above if quota.get(m, ("unknown",))[0] == "use"
                     and not near_exhausted(quota_snapshot, m)]
            if known:
                for m in above:
                    if m not in known:
                        rejected[m] = "quota-snapshot: unknown while measured capacity is eligible"
                above = known
        if above:
            qualified = above
        else:
            best = max(avail, key=lambda m: cells[m].mu)
            for m in avail:
                if m != best:
                    rejected[m] = f"below-bar: mu={cells[m].mu:.1f} < {bar:.1f}"
            qualified = [best]
            bar_note = (
                f" (all below bar {bar:.1f}; kept highest-mu survivor "
                f"{best} at mu={cells[best].mu:.1f})"
            )
        if above:
            for m in avail:
                if m not in above and m not in rejected:
                    rejected[m] = f"below-bar: mu={cells[m].mu:.1f} < {bar:.1f}"
            bar_note = ""

        # Stage 5 — selection.
        is_agentic = execution_mode == "agentic"

        def cost(model):
            if (flat and quota.get(model, ("unknown",))[0] == "use"
                    and not near_exhausted(quota_snapshot, model)):
                return 0.0
            return blended_cost(model, snapshot=quota_snapshot, byok_harness=is_agentic)

        def reset_key(model):
            return binding_window(quota_snapshot, model)[0] if flat else 0.0
        explorable = [
            m
            for m in qualified
            if cells[m].state == CellState.COLD.value or cells[m].sigma >= _HIGH_SIGMA
        ]
        if explorable and self._rng.random() < self.explore_rate:
            chosen = max(
                explorable,
                key=lambda m: (cells[m].sigma, -cost(m), m),
            )
            reason = (
                f"exploration: highest-sigma survivor {chosen} "
                f"(sigma={cells[chosen].sigma:.1f}, state={cells[chosen].state}){bar_note}"
            )
            self._emit_stakes_decision(run_id, stakes, "cost-min", resolved_stakes)
            return RouteDecision(
                model=chosen,
                task_class=task_class,
                reason=reason,
                exploration=True,
                rejected=rejected,
                candidates_considered=cands,
                execution_mode=execution_mode,
                harness=_harness_value(chosen, execution_mode),
                role=role,
            )

        def rank_key(m):
            # Fleet: a near-exhausted plan passes the spawn probe and then runs out mid-card, so
            # it ranks after every other qualified plan, unmeasured ones included.
            last = flat and near_exhausted(quota_snapshot, m)
            return (last, cost(m), reset_key(m), -cells[m].mu, m)

        cost_min = min(qualified, key=rank_key)
        ranking = []
        if flat:
            for i, m in enumerate(sorted(qualified, key=rank_key), 1):
                reset, wname, used = binding_window(quota_snapshot, m)
                if cost(m) == 0.0:
                    resets = (datetime.fromtimestamp(reset, timezone.utc).isoformat(timespec="minutes")
                              if reset != float("inf") else "unknown")
                    why = f"flat-rate use row, equal cost; binding {wname or '?'} window {used}% used, resets {resets}"
                else:
                    why = f"not a measured flat-rate use row; blended_cost={cost(m):.3f}"
                ranking.append({"rank": i, "model": m, "cost": round(cost(m), 4),
                                "mu": round(cells[m].mu, 1), "why": why})
        chosen = cost_min
        premium_note = ""
        for m in qualified:
            if (
                cells[m].state == CellState.SETTLED.value
                # Fleet: equal-cost plans keep their reset order, and a near-exhausted plan
                # (priced, so "dearer") is never promoted over a plan with headroom.
                and (not flat or (cost(m) > cost(cost_min)
                                  and not near_exhausted(quota_snapshot, m)))
                and cells[m].mu - cells[cost_min].mu > _QUALITY_PREMIUM_MU
            ):
                if chosen == cost_min or cells[m].mu > cells[chosen].mu:
                    chosen = m
        if chosen != cost_min:
            premium_note = (
                f" (bounded quality-premium: {chosen} mu={cells[chosen].mu:.1f} "
                f"beats cost-min {cost_min} mu={cells[cost_min].mu:.1f} by >{_QUALITY_PREMIUM_MU:.0f})"
            )
            reason = f"quality-premium pick {chosen}{premium_note}{bar_note}"
        else:
            reason = (
                f"cost-min pick {chosen} "
                f"(blended_cost={cost(chosen):.3f}, "
                f"mu={cells[chosen].mu:.1f}){bar_note}"
            )
            if ranking and ranking[0]["cost"] == 0.0:
                reason += f"; {ranking[0]['why']}"
        self._emit_stakes_decision(run_id, stakes, "cost-min", resolved_stakes)
        return RouteDecision(
            model=chosen,
            task_class=task_class,
            reason=reason,
            exploration=False,
            rejected=rejected,
            candidates_considered=cands,
            execution_mode=execution_mode,
            harness=_harness_value(chosen, execution_mode),
            role=role,
            ranking=ranking,
        )

    def choose_panel(
        self,
        *,
        task_class: str,
        taint_set: set[TaintClass],
        n: int = 3,
        candidates: list[str] | None = None,
        run_id: str | None = None,
        execution_mode: str = "completion",
    ) -> list[str]:
        """Select up to ``n`` models for a fusion panel — RightModel composes the
        budget-trio instead of a hard-coded roster.

        Survivors of the same constraint cascade as :meth:`choose` (taint → breaker →
        capability bar) are ranked cheapest-first and taken **one per provider**, so the
        panel genuinely cross-checks rather than sampling near-duplicates. Stays
        per-task-class and cost-minimal, and evolves as the ledger does. Returns ``[]``
        if nothing survives; may return fewer than ``n`` when fewer distinct providers
        qualify — the caller decides whether quorum (≥2) is met.
        """
        cands = list(candidates) if candidates is not None else list(CANDIDATES.get(task_class, []))
        survivors = [
            m
            for m in cands
            if not taint_check(m, taint_set, run_id).blocked
            and self.breaker.is_available(model_to_provider(m).value)
            and rm_harness.eligible(m, execution_mode)
        ]
        if not survivors:
            return []
        bar = self.matrix.min_bar(task_class)
        cells = {m: self.matrix.cell(task_class, m) for m in survivors}
        above = [m for m in survivors if cells[m].mu >= bar]
        # Safety floor mirrors choose(): if the bar empties the set, keep the best survivor.
        pool = above if above else [max(survivors, key=lambda m: cells[m].mu)]
        panel_is_agentic = execution_mode == "agentic"
        pool.sort(key=lambda m: (blended_cost(m, byok_harness=panel_is_agentic), -cells[m].mu, m))
        picked: list[str] = []
        seen_providers: set[str] = set()
        for m in pool:
            provider = model_to_provider(m).value
            if provider == Provider.AGGREGATOR.value:
                continue
            if any(not is_independent_family(provider, sp) for sp in seen_providers):
                continue
            picked.append(m)
            seen_providers.add(provider)
            if len(picked) >= n:
                break
        return picked

    def record_result(
        self,
        decision: RouteDecision,
        *,
        outcome: str,
        verified: bool,
        cost_usd: float,
        difficulty: float = 0.5,
        lang: str = "en",
        collision_group: str | None = None,
        reviewer: str = "",
        review_kind: str = "none",
        origin: str = "agent",
        basis: str = "",
    ) -> None:
        """Append the outcome to the ledger and update the provider breaker.

        A PASS records breaker success; FAIL/PARTIAL records a breaker failure.
        No-op on the breaker if the decision chose no model. Provenance is recorded
        for attribution: ``author`` is the chosen model, plus ``reviewer``/
        ``review_kind``/``origin``/``basis``. ``verified`` is recorded as the caller
        passes it — the caller decides whether an independent check happened.
        """
        if decision.model is None:
            return
        self.ledger.append(
            task_class=decision.task_class,
            model=decision.model,
            outcome=outcome,
            verified=verified,
            cost_usd=cost_usd,
            difficulty=difficulty,
            lang=lang,
            source="production",
            collision_group=collision_group,
            author=decision.model,
            reviewer=reviewer,
            review_kind=review_kind,
            origin=origin,
            basis=basis,
        )
        provider = model_to_provider(decision.model).value
        if outcome == Outcome.PASS.value:
            self.breaker.record_success(provider)
        else:
            self.breaker.record_failure(provider, kind="error")
