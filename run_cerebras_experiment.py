"""
run_llm_parallel.py
===================
Parallel version of the LLM experiment.

Scenarios are independent, so they can be negotiated concurrently.
Serial execution uses roughly 6 requests/minute; Groq's free tier allows 30,
so running several scenarios at once is a large speedup with no effect on
the results (each negotiation is self-contained).

A token-bucket rate limiter keeps the whole pool under the per-minute cap,
and the checkpoint is written under a lock so parallel workers cannot
corrupt it.

Usage:
    python run_llm_parallel.py            # 20 scenarios, 4 workers
    python run_llm_parallel.py 50         # 50 scenarios
    python run_llm_parallel.py 50 6       # 50 scenarios, 6 workers
"""

import json
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

from reqmorph_cerebras_agents import (
    MODEL,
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
CHECKPOINT = "llm_checkpoint_cerebras.json"
RESULTS = "llm_results_cerebras.json"

# Groq free tier allows 30 requests/minute. Stay below it.
REQUESTS_PER_MINUTE = 20


# ── Rate limiter shared by all workers ─────────────────────────────────────

class RateLimiter:
    """Simple token bucket: blocks until a request slot is free."""

    def __init__(self, per_minute: int):
        self.interval = 60.0 / per_minute
        self.lock = threading.Lock()
        self.next_slot = time.monotonic()

    def acquire(self):
        with self.lock:
            now = time.monotonic()
            if now < self.next_slot:
                wait = self.next_slot - now
            else:
                wait = 0.0
                self.next_slot = now
            self.next_slot += self.interval
        if wait > 0:
            time.sleep(wait)


limiter = RateLimiter(REQUESTS_PER_MINUTE)
ck_lock = threading.Lock()


# ── Wrap the agents so every call passes through the limiter ───────────────

def _buyer_rm(*a, **k):
    limiter.acquire()
    return buyer_agent_reqmorph(*a, **k)


def _buyer_bl(*a, **k):
    limiter.acquire()
    return buyer_agent_baseline(*a, **k)


def _supplier(*a, **k):
    limiter.acquire()
    return supplier_agent(*a, **k)


# ── Deal validation ────────────────────────────────────────────────────────

def deal_is_valid(offer, schema: RequirementSchema) -> bool:
    if offer is None or offer.price is None:
        return False
    if offer.price > schema.max_price:
        return False
    # Locked attributes: only fail on explicit contradiction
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


# ── Negotiation ────────────────────────────────────────────────────────────

def negotiate(schema, envelope, scenario_name, protocol) -> NegotiationResult:
    buyer_fn = _buyer_rm if protocol == "reqmorph" else _buyer_bl
    history: List[str] = []
    transcript: List[str] = []
    supplier_offer = None

    for rnd in range(1, MAX_ROUNDS + 1):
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

        so = _supplier(envelope, bo, rnd, history)
        line = (f"[R{rnd}] SUPPL  attrs={so.requirement_attrs} "
                f"price={so.price} acc={so.accepted} rej={so.rejected} | {so.message}")
        history.append(line)
        transcript.append(line)
        supplier_offer = so

        if so.accepted:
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


# ── One scenario = both protocols ──────────────────────────────────────────

def run_scenario(args):
    name, schema, envelope = args
    kind = classify(schema, envelope)
    try:
        rm = negotiate(schema, envelope, name, "reqmorph")
        bl = negotiate(schema, envelope, name, "baseline")
        return name, {
            "kind": kind,
            "reqmorph_deal": rm.deal_reached,
            "reqmorph_rounds": rm.rounds,
            "reqmorph_price": rm.final_price,
            "baseline_deal": bl.deal_reached,
            "baseline_rounds": bl.rounds,
            "reqmorph_transcript": rm.transcript,
            "baseline_transcript": bl.transcript,
        }, None
    except Exception as e:
        return name, None, str(e)[:120]


# ── Checkpointing ──────────────────────────────────────────────────────────

def load_checkpoint() -> Dict:
    if os.path.exists(CHECKPOINT):
        with open(CHECKPOINT) as f:
            return json.load(f)
    return {"done": {}}


def save_checkpoint(ck: Dict):
    with ck_lock:
        with open(CHECKPOINT, "w") as f:
            json.dump(ck, f, indent=2)


# ── Main ───────────────────────────────────────────────────────────────────

def main(n: int = 20, workers: int = 4, seed: int = 42):
    print("=" * 74)
    print("  ReqMorph — PARALLEL LLM EXPERIMENT")
    print(f"  model: {MODEL}   scenarios: {n}   workers: {workers}")
    print(f"  rate limit: {REQUESTS_PER_MINUTE} requests/minute")
    print("=" * 74)

    df = load_real_tenders()
    scenarios = generate_scenario_set(df, n=n, seed=seed)

    ck = load_checkpoint()
    done = ck["done"]
    pending = [s for s in scenarios if s[0] not in done]

    print(f"\n  cached: {len(done)}   to run: {len(pending)}")
    print(f"  (delete {CHECKPOINT} to start fresh)\n")

    t0 = time.time()
    errors = []
    completed = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_scenario, s): s[0] for s in pending}

        for fut in as_completed(futures):
            name, payload, err = fut.result()
            completed += 1

            if err:
                errors.append((name, err))
                print(f"  [{completed}/{len(pending)}] {name[:30]:<32} "
                      f"ERROR: {err[:45]}")
                continue

            done[name] = payload
            save_checkpoint(ck)
            print(f"  [{completed}/{len(pending)}] {name[:30]:<32} "
                  f"{payload['kind']:<18} "
                  f"RM:{'DEAL' if payload['reqmorph_deal'] else '  - ':<5} "
                  f"BL:{'DEAL' if payload['baseline_deal'] else '  - '}")

    elapsed = time.time() - t0

    # ── Summary ────────────────────────────────────────────────────────
    results = list(done.values())
    total = len(results)
    if total == 0:
        print("\n  No results.")
        return

    rm_deals = sum(r["reqmorph_deal"] for r in results)
    bl_deals = sum(r["baseline_deal"] for r in results)

    by_kind: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"n": 0, "rm": 0, "bl": 0})
    for r in results:
        k = r["kind"]
        by_kind[k]["n"] += 1
        by_kind[k]["rm"] += r["reqmorph_deal"]
        by_kind[k]["bl"] += r["baseline_deal"]

    print("\n" + "=" * 74)
    print(f"  RESULTS   ({elapsed/60:.1f} minutes, {len(errors)} errors)")
    print("=" * 74)
    print(f"\n  {'Scenario type':<22}{'n':>5}{'ReqMorph':>14}{'Baseline':>14}")
    print("  " + "-" * 55)
    for k in ["feasible_at_ideal", "spec_blocked", "spec_impossible",
              "price_blocked"]:
        d = by_kind.get(k)
        if not d:
            continue
        print(f"  {k:<22}{d['n']:>5}"
              f"{d['rm']:>9} ({d['rm']/d['n']*100:>3.0f}%)"
              f"{d['bl']:>9} ({d['bl']/d['n']*100:>3.0f}%)")
    print("  " + "-" * 55)
    print(f"  {'OVERALL':<22}{total:>5}"
          f"{rm_deals:>9} ({rm_deals/total*100:>3.0f}%)"
          f"{bl_deals:>9} ({bl_deals/total*100:>3.0f}%)")
    print(f"\n  Gain: +{(rm_deals-bl_deals)/total*100:.1f} percentage points")

    if errors:
        print(f"\n  {len(errors)} scenarios errored (re-run to retry):")
        for nm, e in errors[:5]:
            print(f"    {nm[:30]}: {e[:50]}")

    with open(RESULTS, "w") as f:
        json.dump({
            "n": total,
            "model": MODEL,
            "max_rounds": MAX_ROUNDS,
            "workers": workers,
            "elapsed_minutes": round(elapsed / 60, 2),
            "errors": len(errors),
            "reqmorph_deals": rm_deals,
            "baseline_deals": bl_deals,
            "reqmorph_pct": round(rm_deals / total * 100, 1),
            "baseline_pct": round(bl_deals / total * 100, 1),
            "gain_pp": round((rm_deals - bl_deals) / total * 100, 1),
            "by_kind": {k: dict(v) for k, v in by_kind.items()},
        }, f, indent=2)
    print(f"\n  Saved to {RESULTS}  (transcripts in {CHECKPOINT})")
    print("=" * 74)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    main(n=n, workers=w)
