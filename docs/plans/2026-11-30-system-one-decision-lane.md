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
| `system1_score` | Ordinal ranking / relevance score across `<= 200` items | ~1–2.5s parallel batch | `auto` (NDCG / lexical-trap suite) |

## 2. Routing Cascade (`taint → availability → capability → cost`)

1. **Taint (`TaintClass` in `action_receipt.py`):**
   - `AUTH_SECRETS`, `PAYMENT_DATA`, `CUSTOMER_PII`, `PROSPECT_PII`, `VOICE_DNA`, `FAMILY_PERSONAL`: **blocked** from external System-1 APIs (TypeSafe Jev) unless an explicit ZDR / self-hosted endpoint (e.g. local Qwen reranker or self-hosted Cloudflare Clef) is cleared.
   - `PUBLIC` and cleared `INTERNAL` / `PRIVATE_REPO_CODE` (when explicitly allowlisted per capability): permitted for external System-1 calls.
2. **Availability (`circuit_breaker.py`):**
   - Any System-1 call **must fail neutral** (`None` / `NO_OPINION`), falling back cleanly to the caller's deterministic local scorer.
3. **Capability & Anti-Goodhart Guard:**
   - **The One-Second Boundary:** `system1_*` models are ineligible for outcome-ledger verification (`completion_claim` / `evidence_strength`); only deterministic verifiers or System-2 / human reviewers settle ledger predictions.
   - Golden-set regression gate on any model bump (policy flip rate `<= 3%`, paraphrase flip rate `<= 5%`).
4. **Cost:**
   - Choose among cleared System-1 engines (local heuristic `$0` → self-hosted Clef / Qwen reranker → TypeSafe `jev-1.13.0` → fast first-party nano models like `gpt-5-nano` / `gemini-flash-lite`).

## 3. Verification Plan (When Approved)
- Unit tests in `tests/test_rightmodel_system1.py`: assert taint blocks `AUTH_SECRETS`/`VOICE_DNA`, circuit breaker fail-neutral returns deterministic fallback, and `system1_*` classes cannot settle outcome ledger rows.
