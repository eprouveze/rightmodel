# Plan: System-1 Decision Lane in RightModel

- **Date:** 2026-11-30
- **Status:** Proposed design (awaiting Emmanuel's go before implementation)
- **Context:** RightModel (`src/rightmodel/rightmodel_types.py`) currently defines 10 generative `TaskClass` values (`coding`, `content_writing`, `design`, `planning_pm`, `marketing`, `data_analysis`, `debugging`, `testing`, `security_check`, `research`). It does not yet model sub-second System-1 decision primitives (`binary_noul`, `bounded_choice`, `semantic_score`) used by UI action autocomplete, bounded catalog filters, and shadow triage gates.

## 1. Proposed Typed `system1` Task Classes

Add three typed System-1 classes (or a `system1` lane taxonomy alongside `TaskClass`):

| Class | Contract | Typical Latency / Cost | `SCORING_MODE` |
|---|---|---|---|
| `system1_noul` | Binary probability `[0..1]` with uncertainty band (`0.30–0.70` = `NO_OPINION`) | ~200–350ms / ~$0.00002 | `auto` (offline golden replay) |
| `system1_choice` | Bounded categorical choice + mandatory escape hatch (`freeform` / `none`) | ~200–350ms / ~$0.00002 | `auto` (collision eval) |
| `system1_score` | Ordinal ranking / relevance score across `<= 200` items (local fast-path <2ms; bounded parallel batch with hard deadline & fail-neutral fallback) | <2ms local / 1–2.5s bounded batch | `auto` (NDCG / lexical-trap suite) |

## 2. Routing Cascade (`taint → availability → capability → cost`)

1. **Taint (`TaintClass` in `action_receipt.py`) — enforced pre-call, deny by default:**
   - `AUTH_SECRETS`: **unconditionally blocked** from ALL models and System-1 endpoints (never sent even to ZDR or self-hosted endpoints).
   - `PAYMENT_DATA`, `CUSTOMER_PII`, `PROSPECT_PII`, `VOICE_DNA`, `FAMILY_PERSONAL`, `INFERRED_PII`, `UNPUBLISHED_STRATEGY`, `STEALTH_IDENTITY_LINKAGE`, `REPLY_CONTENT` (and any future/unnamed `TaintClass` by default): **denied** from external System-1 APIs (TypeSafe Jev); only eligible if explicitly cleared for an approved local/ZDR endpoint.
   - `PUBLIC` and explicitly allowlisted `INTERNAL` / `PRIVATE_REPO_CODE` capabilities: permitted for cleared System-1 calls, enforced directly in the System-1 call path before dispatch.
2. **Availability (`circuit_breaker.py`):**
   - Any System-1 call **must fail neutral** (`None` / `NO_OPINION`), falling back cleanly to the caller's deterministic local scorer.
3. **Capability & Anti-Goodhart Guard:**
   - **The One-Second Boundary:** `system1_*` models are ineligible for outcome-ledger verification (`completion_claim` / `evidence_strength`); only deterministic verifiers or System-2 / human reviewers settle ledger predictions.
   - Golden-set regression gate on any model bump (policy flip rate `<= 3%`, paraphrase flip rate `<= 5%`).
4. **Cost:**
   - Choose among cleared System-1 engines (local heuristic `$0` → self-hosted Clef / Qwen reranker → TypeSafe `jev-1.13.0` → fast first-party nano models like `gpt-5-nano` / `gemini-flash-lite`).

## 3. Verification Plan (When Approved)
- Unit tests in `tests/test_rightmodel_system1.py`: assert taint blocks `AUTH_SECRETS`/`VOICE_DNA`, circuit breaker fail-neutral returns deterministic fallback, and `system1_*` classes cannot settle outcome ledger rows.
