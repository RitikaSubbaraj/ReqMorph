"""
run_llm_experiment.py
=====================
Runs ReqMorph vs price-only baseline using ACTUAL Gemini LLM agents
on the randomized, real-data-grounded scenarios.

This is the real test: the deterministic experiment showed the mechanism
works in principle. This shows whether an LLM agent actually FINDS the
overlap when one exists.

Checkpointing: progress is saved after every scenario, so a run
interrupted by rate limits can be resumed without repeating work.

Usage:
    python run_llm_experiment.py            # default 20 scenarios
    python run_llm_experiment.py 50         # 50 scenarios
"""

import json
import os
import sys
import time
from typing import Dict, List

from reqmorph_groq_agents import (
    buyer_agent_baseline,
    buyer_agent_reqmorph,
    supplier_agent,
)
from reqmorph_real_data import load_real_tenders
from reqmorph_scenario_gen import classify, generate_scenario_set
from reqmorph_schema import (
    CapabilityEnvelope,
    NegotiationResult,
    RequirementSchema,
)

MAX_ROUNDS = 3
CHECKPOINT = "llm_checkpoint.json"


# ── Validation of a claimed deal ───────────────────────────────────────────

def deal_is_valid(offer, schema: RequirementSchema) -> bool:
    """
    Verify a claimed agreement actually satisfies the buyer.
    The LLM may claim acceptance incorrectly, so we check independently.
    """
    if offer is None:
        return False
    if offer.price is None or offer.price > schema.max_price:
        return False
    # Locked attributes: only fail if the offer explicitly CONTRADICTS one.
    # A supplier omitting them means "no objection", not a violation.
    for k, v in schema.locked.items():
        if k in offer.requirement_attrs:
            if str(offer.requirement_attrs[k]) != str(v):
                return False
    for k, attr in schema.mutable.items():
        val = offer.requirement_attrs.get(k)
        if val is None:
            return False
        try:
            if not attr.is_within_bounds(float(val)):
                return False
        except (TypeError, ValueError):
            return False
    return True


# ── Negotiation loop ───────────────────────────────────────────────────────

def negotiate(
    schema: RequirementSchema,
    envelope: CapabilityEnvelope,
    scenario_name: str,
    protocol: str,
) -> NegotiationResult:
    """Run one negotiation. protocol is 'reqmorph' or 'baseline'."""

    buyer_fn = buyer_agent_reqmorph if protocol == "reqmorph" else buyer_agent_baseline
    history: List[str] = []
    transcript: List[str] = []
    supplier_offer = None

    for rnd in range(1, MAX_ROUNDS + 1):
        # Buyer turn
        bo = buyer_fn(schema, supplier_offer, rnd, history)
        line = (f"[R{rnd}] BUYER  attrs={bo.requirement_attrs} "
                f"price={bo.price} acc={bo.accepted} rej={bo.rejected} | {bo.message}")
        history.append(line)
        transcript.append(line)

        if bo.rejected:
            return NegotiationResult(scenario_name, protocol, False, rnd,
                                     None, None, "buyer rejected", transcript)

        if bo.accepted and supplier_offer is not None:
            if deal_is_valid(supplier_offer, schema):
                return NegotiationResult(scenario_name, protocol, True, rnd,
                                         supplier_offer.price,
                                         supplier_offer.requirement_attrs,
                                         "buyer accepted", transcript)

        # Supplier turn
        so = supplier_agent(envelope, bo, rnd, history)
        line = (f"[R{rnd}] SUPPL  attrs={so.requirement_attrs} "
                f"price={so.price} acc={so.accepted} rej={so.rejected} | {so.message}")
        history.append(line)
        transcript.append(line)
        supplier_offer = so

        if so.accepted:
            # Supplier claims acceptance - but verify it isn't still counter-offering.
            # Build the deal from what the SUPPLIER actually stated, falling back
            # to the buyer's values only for attributes the supplier omitted.
            agreed = dict(bo.requirement_attrs)
            agreed.update(so.requirement_attrs)
            candidate = type(bo)(rnd, "agreed", agreed,
                                 so.price if so.price else bo.price)
            if deal_is_valid(candidate, schema):
                return NegotiationResult(scenario_name, protocol, True, rnd,
                                         candidate.price,
                                         candidate.requirement_attrs,
                                         "supplier accepted", transcript)

        if so.rejected:
            return NegotiationResult(scenario_name, protocol, False, rnd,
                                     None, None, "supplier rejected", transcript)

    return NegotiationResult(scenario_name, protocol, False, MAX_ROUNDS,
                             None, None, "max rounds reached", transcript)


# ── Experiment ─────────────────────────────────────────────────────────────

def load_checkpoint() -> Dict:
    if os.path.exists(CHECKPOINT):
        with open(CHECKPOINT) as f:
            return json.load(f)
    return {"done": {}}


def save_checkpoint(ck: Dict):
    with open(CHECKPOINT, "w") as f:
        json.dump(ck, f, indent=2)


def main(n: int = 20, seed: int = 42):
    print("=" * 74)
    print("  ReqMorph — LIVE LLM EXPERIMENT (Gemini)")
    print(f"  {n} randomized scenarios from real Karnataka tenders")
    print("=" * 74)

    df = load_real_tenders()
    scenarios = generate_scenario_set(df, n=n, seed=seed)

    ck = load_checkpoint()
    done = ck["done"]

    print(f"\n  Already completed: {len(done)} scenarios")
    print("  (delete llm_checkpoint.json to start fresh)\n")

    for i, (name, schema, envelope) in enumerate(scenarios, start=1):
        if name in done:
            print(f"  [{i}/{n}] {name[:34]:<36} (cached)")
            continue

        kind = classify(schema, envelope)
        print(f"  [{i}/{n}] {name[:34]:<36} {kind}")

        try:
            rm = negotiate(schema, envelope, name, "reqmorph")
            time.sleep(0.2)
            bl = negotiate(schema, envelope, name, "baseline")
            time.sleep(0.2)
        except Exception as e:
            print(f"        SKIPPED (error): {str(e)[:80]}")
            save_checkpoint(ck)
            continue

        done[name] = {
            "kind": kind,
            "reqmorph_deal": rm.deal_reached,
            "reqmorph_rounds": rm.rounds,
            "reqmorph_price": rm.final_price,
            "baseline_deal": bl.deal_reached,
            "baseline_rounds": bl.rounds,
            "reqmorph_transcript": rm.transcript,
            "baseline_transcript": bl.transcript,
        }
        save_checkpoint(ck)

        print(f"        ReqMorph: {'DEAL' if rm.deal_reached else 'no deal':<8}"
              f"({rm.rounds}r)   Baseline: "
              f"{'DEAL' if bl.deal_reached else 'no deal':<8}({bl.rounds}r)")

    # ── Summary ────────────────────────────────────────────────────────
    results = list(done.values())
    total = len(results)
    rm_deals = sum(r["reqmorph_deal"] for r in results)
    bl_deals = sum(r["baseline_deal"] for r in results)

    by_kind: Dict[str, Dict[str, int]] = {}
    for r in results:
        k = r["kind"]
        by_kind.setdefault(k, {"n": 0, "rm": 0, "bl": 0})
        by_kind[k]["n"] += 1
        by_kind[k]["rm"] += r["reqmorph_deal"]
        by_kind[k]["bl"] += r["baseline_deal"]

    print("\n" + "=" * 74)
    print("  LIVE LLM RESULTS")
    print("=" * 74)
    print(f"\n  {'Scenario type':<22}{'n':>5}{'ReqMorph':>13}{'Baseline':>13}")
    print("  " + "-" * 54)
    for k in ["feasible_at_ideal", "spec_blocked", "spec_impossible", "price_blocked"]:
        d = by_kind.get(k)
        if not d:
            continue
        print(f"  {k:<22}{d['n']:>5}"
              f"{d['rm']:>8} ({d['rm']/d['n']*100:>3.0f}%)"
              f"{d['bl']:>8} ({d['bl']/d['n']*100:>3.0f}%)")
    print("  " + "-" * 54)
    print(f"  {'OVERALL':<22}{total:>5}"
          f"{rm_deals:>8} ({rm_deals/total*100:>3.0f}%)"
          f"{bl_deals:>8} ({bl_deals/total*100:>3.0f}%)")
    print(f"\n  Gain: +{(rm_deals-bl_deals)/total*100:.1f} percentage points")

    with open("llm_results.json", "w") as f:
        json.dump({
            "n": total,
            "model": "gemini-flash-latest",
            "reqmorph_deals": rm_deals,
            "baseline_deals": bl_deals,
            "reqmorph_pct": round(rm_deals / total * 100, 1),
            "baseline_pct": round(bl_deals / total * 100, 1),
            "gain_pp": round((rm_deals - bl_deals) / total * 100, 1),
            "by_kind": by_kind,
        }, f, indent=2)
    print("\n  Saved to llm_results.json (transcripts in llm_checkpoint.json)")
    print("=" * 74)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    main(n=n)
