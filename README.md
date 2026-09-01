# ReqMorph

**Requirement-Mutable Agentic Negotiation for Multi-Tier Supply Chain Co-Design**

Most agentic procurement negotiation systems treat the requirement/spec as
fixed and only negotiate price, quantity, or delivery terms. ReqMorph treats
the requirement itself as a bounded, jointly-negotiable variable — co-designed
by buyer and supplier agents alongside price and terms — so that a deal
blocked purely by an over-tight spec under adverse market conditions can
still be recovered by relaxing the spec within pre-approved bounds, instead
of failing outright or requiring slow manual renegotiation.

See `PROGRESS.md` for exactly what is implemented so far versus what remains
future work, mapped against the six research objectives.

## Architecture

```
Requirement (schema.py)          Capability envelope (capability.py)
  mutable/locked attributes  <-->   spec-cost-lead-time ranges,
  + mutation bounds                 not a single quote

        BuyerAgent  <----- Offer ----->  SupplierAgent
       (agents.py)      (offer.py)        (agents.py)
            \                                /
             \--- NegotiationEngine ---------/
                     (engine.py)
                  alternating-offers protocol
                  produces a full transcript

        Guardrail (guardrail.py): intercepts mutations to
        compliance-sensitive attributes before they're applied

        Policy backends (policy.py / llm_policy.py):
          rule  -> deterministic time-dependent concession strategy
          llm   -> Anthropic tool-use structured offer generation,
                   falling back to `rule` if no API key/response
```

Every mutation a policy proposes — rule-based or LLM — is re-validated
against the requirement's own declared bounds and the guardrail before it
is ever applied; a policy's output is a proposal, not a trusted write.

## Repository layout

```
reqmorph/
  schema.py         Requirement schema: mutable/locked attributes, mutation bounds
  capability.py     Supplier capability envelopes (spec -> price/lead-time)
  offer.py          The Offer exchanged between agents each round
  guardrail.py      Human-approval gate for compliance-sensitive mutations
  policy.py         Rule-based negotiation strategies (buyer + supplier)
  llm_policy.py     LLM (Anthropic tool-use) negotiation strategies, with fallback
  agents.py         BuyerAgent / SupplierAgent stateful wrappers
  engine.py         Alternating-offers negotiation engine + transcript
  scenarios.py      3 sample scenarios (electronics, packaging, specialty material)
  metrics.py        Deal-recovery rate, deal rate, efficiency (rounds-to-deal)
  run_experiment.py CLI: runs all scenarios, writes results/*.json
tests/              pytest suite (36 tests) covering every module above
results/            Committed sample output: per-scenario transcripts + summary
```

## Running it

```bash
pip install -r requirements.txt   # anthropic is optional, only pytest is required to test
python -m reqmorph.run_experiment              # prints a comparison table + writes results/
python -m pytest -q                            # 36 tests
```

To exercise the LLM policy backend instead of the default rule-based one,
set `ANTHROPIC_API_KEY` and construct agents with `backend="llm"` — see
`reqmorph/agents.py`. Without a key, `backend="llm"` behaves identically to
`backend="rule"` (documented fallback, exercised by `tests/test_llm_policy.py`).

## What the sample experiment shows

`results/summary.json` (regenerate with `python -m reqmorph.run_experiment`):
in a calm market, both a requirement-mutable buyer and a fixed-spec
("baseline") buyer close every scenario, but the mutable buyer converges in
roughly half the rounds. Under a simulated market shock (a commodity/freight
cost spike applied to the supplier's capability envelope), the fixed-spec
baseline fails to close 3/3 scenarios, while the requirement-mutable buyer
recovers the deal in 2/3 by relaxing a bounded, non-safety-critical attribute
(e.g. tolerance, recycled content) — and still fails on the third, where the
shock is severe enough that no in-bounds spec relaxation restores a viable
price. That mixed result is deliberate: it's the honest, discussable evidence
the methodology calls for, not a manufactured 100%.
