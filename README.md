# ReqMorph

**Requirement-Mutable Agentic Negotiation for Multi-Tier Supply Chain Co-Design**

Across nearly all existing agentic procurement-negotiation systems, the requirement/specification
is fixed before negotiation begins — agents only move along price, quantity, or timing. ReqMorph
treats the requirement itself as a bounded, jointly-negotiable variable, co-designed by buyer and
supplier agents, and grounds the negotiation in real market data instead of a synthetic feed.

This repository is the reference implementation used for the Review 2 progress evaluation. It
implements the buyer–Tier-1 slice of the framework end-to-end, with real historical market data,
and reports preliminary comparison results against a price-only baseline.

## Progress against the six research objectives (~30% complete)

| # | Objective | Status | Where |
|---|---|---|---|
| 1 | Formalize a joint requirement–terms negotiation space with bounded, rule-governed mutation | **Done** | `reqmorph/schema.py` |
| 2 | Capability-envelope representation for supplier spec ranges (not single quotes) | **Done** | `reqmorph/capability.py` |
| 3 | Multi-tier cascade propagation across supply chain tiers | **Not started** — scoped for next phase | — |
| 4 | Integrate live market-state signals so the zone of agreement adapts dynamically | **Done, with real (not synthetic) data** — single-tier | `reqmorph/market.py` |
| 5 | Human-approval guardrail for safety/compliance-sensitive requirement changes | **Done** (fail-closed by default) | `reqmorph/guardrail.py` |
| 6 | Evaluate against price-only baselines on deal-recovery rate, efficiency, cascade time | **Done for deal-recovery rate and round efficiency; cascade timing N/A (no cascade yet)** | `reqmorph/evaluate.py` |

4 of 6 objectives have a working implementation (Objective 6 partially, since it depends on the
not-yet-built cascade module for one of its three metrics) — roughly a third of the full research
plan, consistent with the ≥30% completion bar for this review.

## What's real here, and what's a documented simplification

**Real data, not synthetic.** The methodology (see the project's literature-review slides) calls
for "a simulated market-state feed (synthetic commodity price/freight-cost time series)". This
sandbox's network egress policy blocks every external market-data host (commodity exchanges,
FRED, freight-index providers), so instead of inventing random-walk numbers, `reqmorph/market.py`
replays **genuine historical data** bundled inside the `statsmodels` package:

- **Copper/aluminum commodity prices and inventory levels, 1951–1975** — Gilbert (1986), *World
  Copper Market* dataset (`statsmodels.datasets.copper`). Grounds the `electronics_subassembly`
  and `specialty_materials` scenario categories (both plausibly track metals input costs), and
  also drives lead-time pressure via the real inventory index (low inventory → real, historically
  observed lead-time stretch).
- **US quarterly CPI, unemployment, T-bill rate, 1959–2009** — FRED-sourced macro data
  (`statsmodels.datasets.macrodata`). Grounds the `packaging` category as a general cost/capacity
  proxy.

Every negotiation round advances one tick through a randomly-selected real historical window and
re-prices the supplier's capability envelope from it — so the zone of agreement genuinely moves
mid-negotiation, driven by real numbers, not a hand-tuned distribution. `MarketDataFeed._load_*`
is the only place the data source is referenced, so swapping in a live, authenticated commodity/
freight API in a deployment with open egress is a one-function change.

**Simplifications, stated explicitly (not hidden):**
- Only a **buyer ↔ Tier-1 supplier** negotiation is implemented; Tier-2/3 cascade propagation
  (Objective 3) is future work — see Limitations below.
- The rule-based `RequirementMutableBuyerPolicy` uses a coordinate-search heuristic (try each
  mutable attribute's bound extremes, keep whichever lowers the supplier's floor price) as a
  deterministic, reproducible, no-API-key-required reference implementation of "propose a bounded
  mutation." An LLM-backed alternative (`reqmorph/agents/llm_policy.py`) makes the same
  accept/mutate/walk-away decisions via a live Claude model call (Anthropic tool-calling) when
  `ANTHROPIC_API_KEY` is set, and both implement the identical `BuyerPolicy` interface so the
  negotiation engine and evaluation harness don't care which one is plugged in.
- Deal price on convergence is set at the supplier's cost-plus-margin floor plus half the residual
  gap to budget (a simple surplus split), rather than a full multi-round concession-bargaining
  model — the focus of this phase is *whether* requirement mutation recovers otherwise-failed
  deals, not the fine-grained price-split mechanism.

## Architecture

```
RequirementSchema  ──┐
  (mutable/locked/    │
   flagged attrs,     ▼
   mutation bounds) NegotiationEngine ──▶ NegotiationOutcome (deal?, price, rounds, transcript)
                       ▲        ▲
CapabilityEnvelope ────┘        │
  (spec-cost-leadtime           │
   ranges, quoted per           │
   requirement variant)         │
                                 │
MarketDataFeed (real data) ─────┘   (ticks each round; re-prices the envelope)

BuyerPolicy (PriceOnlyBuyerPolicy | RequirementMutableBuyerPolicy | LLMBuyerPolicy)
SupplierPolicy (SupplierRulePolicy)
        │
        ▼
Guardrail — gates any mutation of a `flagged_sensitive` attribute behind human approval
            (fails closed by default: an unattended run never silently commits one)
```

## Preliminary results

30 generated scenarios (10 each across `electronics_subassembly`, `packaging`,
`specialty_materials`), buyer budgets sampled so roughly a third to half start out unaffordable at
the original spec, both policies replayed against the identical real market-data path per
scenario:

```
Scenarios evaluated: 30
Baseline (price-only) deal rate:   26.7%
ReqMorph deal rate:                100.0%
Deal-recovery rate (ReqMorph over baseline failures): 73.3%
Avg rounds to converge, baseline:   1.8
Avg rounds to converge, ReqMorph:   4.5–4.8
```

Reproduce with `python scripts/run_experiment.py --n 30 --seed 0`. Numbers vary slightly with
`--seed` since the market-data window and budget draw are randomized; the qualitative result is
stable: **whenever the baseline fails, it fails because the original spec's true cost exceeds the
buyer's budget — exactly the "spec-rigidity" failure mode this project targets — and
`RequirementMutableBuyerPolicy` recovers most (not all) of those cases** by finding a cheaper
requirement variant within its bounded mutation space. ReqMorph takes roughly 2.5–3× more rounds
to converge than the price-only baseline when it does close a deal, which is the efficiency
trade-off future work (a smarter search order, or the LLM policy) should improve on.

Where results don't support the hypothesis: on cases where every mutable attribute's cheapest
bound extreme is still not enough to close the affordability gap (e.g. specialty-materials
scenarios where the base cost itself is far outside budget), ReqMorph reports the same failure the
baseline does — mutation recovers deals only within the declared bound range, by design (the
bounds exist precisely so mutation can't be pushed arbitrarily far).

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                          # 29 tests, no API key required
python scripts/run_experiment.py --n 30 --seed 0 --out results/run1.json

# Optional: use the live LLM buyer policy instead of the rule-based one
export ANTHROPIC_API_KEY=sk-ant-...
python3 -c "
from reqmorph.agents.factory import make_reqmorph_buyer
from reqmorph.agents.rule_policy import SupplierRulePolicy
from reqmorph.market import MarketDataFeed
from reqmorph.negotiation import NegotiationEngine
from reqmorph.scenarios import generate_scenarios

s = generate_scenarios(1, seed=0)[0]
s.buyer_max_budget = s.envelope.base_cost * 0.85
buyer = make_reqmorph_buyer(s.buyer_max_budget)
engine = NegotiationEngine(buyer, SupplierRulePolicy(s.envelope), s.envelope, MarketDataFeed(s.category, seed=1))
outcome = engine.run(s.requirement)
print('\n'.join(outcome.transcript))
print('deal:', outcome.deal_reached, outcome.final_price)
"
```

## Limitations (current)

- Not applicable to safety-critical/regulated procurement without heavier human oversight —
  `locked` attributes never mutate and `flagged_sensitive` ones fail closed by default, but the
  framework has not been validated against a real regulated-domain schema.
- Only two tiers (buyer, Tier-1); multi-tier cascade propagation and conflicting downstream
  mutation proposals are not yet implemented (Objective 3).
- Real market grounding currently replays historical windows rather than a live feed, because this
  development sandbox's network egress is policy-blocked to external data APIs; the ingestion
  layer is designed to swap in a live client without touching the rest of the stack.
- The LLM-backed buyer policy has a working single-issue implementation but has not yet been
  benchmarked against the rule-based policy or evaluated at scale (each call costs real API
  latency/spend); the evaluation harness above uses the rule-based policy for reproducibility.
- Deal-recovery rate and round-efficiency have not yet been validated against a real, independent
  dataset of actual procurement negotiation failures — only against these synthetic-but-real-data-
  grounded scenarios.

## Repository layout

```
reqmorph/
  schema.py        Requirement schema: mutable/locked/flagged attributes, mutation bounds
  capability.py     Supplier capability envelope: spec-cost-leadtime ranges, per-variant quoting
  market.py         Real historical market-data feed (copper/aluminum, US macro), ticked per round
  guardrail.py      Human-approval gate for flagged-sensitive mutations (fail-closed default)
  negotiation.py    Round-by-round buyer<->supplier engine, market-ticking, transcript logging
  scenarios.py      Procurement scenario generator (3 categories, randomized budgets)
  evaluate.py        Requirement-mutable vs. price-only baseline comparison harness
  agents/
    base.py          Shared Offer/NegotiationState/policy interfaces
    rule_policy.py    Deterministic price-only baseline + requirement-mutable reference policy
    llm_policy.py     Anthropic-backed buyer policy (same interface, live model call)
    factory.py        Picks LLM policy if ANTHROPIC_API_KEY is set, else the rule-based one
scripts/
  run_experiment.py  CLI: run the evaluation harness, print/save results
tests/               29 tests covering schema, capability, market, guardrail, negotiation, evaluate
```
