# ReqMorph — Progress Against Review 2 Objectives

Status snapshot for Review 2 (Guide approval due 1 Sept 2026). Overall
completion: **~30–35%** of the full proposed scope — objectives 1, 2 and part
of 6 are implemented and tested on single-tier scenarios; objectives 3, 4
and 5 are scaffolded at most and remain future work. This file is the
evidence trail for the "Progress achieved so far" bullet on Slide 10–11 and
the honest baseline for the "where results don't support the hypothesis"
discussion on Slide 12.

## Objective-by-objective status

| # | Objective | Status | Evidence |
|---|---|---|---|
| 1 | Formalize a joint requirement–terms negotiation space with bounded, rule-governed mutation | **Done** | `reqmorph/schema.py` — `Requirement`/`RequirementAttribute` with `mutable`, `min_value`/`max_value`/`allowed_values`, and mutation validation that raises rather than silently clamps. Tests: `tests/test_schema.py` (9 tests). |
| 2 | Capability-envelope representation so suppliers expose ranges, not single quotes | **Done** | `reqmorph/capability.py` — `SupplierCapabilityEnvelope` prices any in-bounds spec via a cost/lead-time slope model instead of one fixed quote. Tests: `tests/test_capability.py` (6 tests). |
| 2 (cont.) | LLM-agent implementation (buyer/supplier) using structured prompting + tool calls | **Partial** | `reqmorph/llm_policy.py` implements real Anthropic tool-use calls (`propose_offer` tool schema) with server-side re-validation of every proposed mutation. **Not yet exercised end-to-end**: no `ANTHROPIC_API_KEY` in the current dev/test environment, so only the fallback path (`tests/test_llm_policy.py`) is verified. The primary tested pipeline is the deterministic rule-based policy (`reqmorph/policy.py`), which is what `run_experiment.py` and the scenario tests actually run. |
| 3 | Multi-tier cascade propagation (Tier-1 change -> Tier-2/3 renegotiation triggers) | **Not started** | No `Tier-2`/cascade module exists yet. `engine.py` runs a single buyer-supplier pair only. |
| 4 | Live market-state signals dynamically adapting the zone of agreement | **Partial / simplified** | `reqmorph/scenarios.py` applies a *static* market-shock multiplier to a supplier's capability envelope at scenario setup (`calm` vs. `shocked` variants), not a continuously-updating feed integrated mid-negotiation. This is enough to demonstrate deal recovery under a market condition, but not real-time grounding during a single negotiation. |
| 5 | Human-approval guardrail for compliance/safety-sensitive mutations | **Scaffold only** | `reqmorph/guardrail.py` — `ApprovalGate` blocks auto-mutation of any `compliance_sensitive=True` attribute unless pre-approved or a callback grants it; wired into both the rule-based and LLM buyer policies. No real approval UI/workflow or audit trail yet. Test: `tests/test_policy.py::test_compliance_sensitive_attribute_is_skipped_without_approval`. |
| 6 | Evaluate vs. price-only baselines on deal-recovery rate, negotiation efficiency, cascade time | **Partial** | `reqmorph/metrics.py` + `run_experiment.py` compute deal-recovery rate and mean rounds-to-deal across 3 scenarios, comparing a requirement-mutable buyer against a fixed-spec ("baseline", price-only) buyer built from the *same* policy/engine code with mutation disabled — directly operationalizing the literature gap (Slide 4–6, row 3: AgenticPay-style price-only convergence). Cascade propagation time is **not measured** (Objective 3 doesn't exist yet). |

## Methodology checklist (Slide 10–11)

1. ✅ Requirement schema + mutation-bound rules formalized (`schema.py`).
2. ⚠️ Buyer/supplier agent prompts implemented (`llm_policy.py`) but tested only via fallback in this environment; the rule-based policy (`policy.py`) is what's actually exercised end-to-end and is what the results below come from.
3. ⚠️ Market-state feed exists only as a static per-scenario shock, not a mid-negotiation-updating synthetic time series.
4. ✅ Single-tier simulation testbed built and tested (`engine.py`, `tests/test_engine.py`, `tests/test_scenarios.py`) — 3 scenarios (electronics sub-assembly, packaging, specialty material), each run in calm and shocked market variants.
5. ✅ Baseline price-only negotiation agent reproduced for comparison (same engine, `allow_mutation=False`).

Two-tier (Buyer → Tier-1 → Tier-2) cascade propagation from the methodology
is **not implemented** — this is the single largest remaining item and the
natural next milestone after Review 2.

## Results so far (Slide 12 material)

Run `python -m reqmorph.run_experiment` to regenerate; committed output is in
`results/`.

- **Calm market**: both buyer variants close all 3/3 scenarios; the
  requirement-mutable buyer converges in a mean of 5.0 rounds vs. 9.7 for the
  fixed-spec baseline — a negotiation-efficiency gain even when mutation
  isn't strictly necessary to reach a deal.
- **Shocked market** (simulated commodity/freight cost spike): the
  fixed-spec baseline fails to close **any** of the 3 scenarios
  (`no_deal_max_rounds`). The requirement-mutable buyer recovers the deal in
  **2 of 3** (electronics sub-assembly, packaging) by relaxing a bounded,
  non-safety-critical attribute (tolerance, recycled content) toward the
  supplier's cheaper-to-produce end of its capability range.
- **Where the hypothesis does *not* hold**: in the specialty-material
  scenario, the shock is severe enough that even the loosest in-bounds spec
  still prices above the buyer's reservation ceiling — mutation alone cannot
  manufacture a zone of agreement that doesn't exist. Deal-recovery rate
  across the 3 scenarios: **66.7%**, not 100% — reported as-is because a
  perfect result on a hand-built scenario set would be a red flag, not a
  finding.

## Honest limitations of the current implementation

- All 3 scenarios and their shock magnitudes are hand-authored, not sampled
  from real procurement data — see "Limitations" on Slide 14.
- The concession strategy is a single hand-tuned time-dependent schedule
  (Faratin-style), not learned or benchmarked against alternative negotiation
  strategies from the literature (e.g. Kirshner et al. 2026, AgenticPay 2026)
  beyond the structural "price-only vs. requirement-mutable" comparison.
  Reproducing those papers' own protocols exactly is future work.
- Guardrail is a schema-level interceptor, not a governance system: it has
  no audit log, no notion of *who* approves, and no UI.
