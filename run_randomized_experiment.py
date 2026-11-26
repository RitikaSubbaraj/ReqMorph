"""
run_randomized_experiment.py
============================
ReqMorph vs price-only baseline on RANDOMIZED scenarios.

Unlike the earlier hand-constructed set, supplier capabilities here are
SAMPLED, so ReqMorph can legitimately fail. The reported deal rate is
therefore meaningful rather than circular.

Deterministic given the seed → exactly reproducible.

Run: python run_randomized_experiment.py
"""

import json
from collections import defaultdict

from reqmorph_real_data import (
    category_statistics,
    failure_statistics,
    load_real_tenders,
)
from reqmorph_scenario_gen import classify, generate_scenario_set


# ── Protocol decision rules ────────────────────────────────────────────────

def price_acceptable(schema, envelope) -> bool:
    return envelope.min_price <= schema.max_price


def baseline_deal(schema, envelope) -> bool:
    """Price-only: spec is FIXED at ideal. Supplier must meet it exactly."""
    if not price_acceptable(schema, envelope):
        return False
    for k, attr in schema.mutable.items():
        if k in envelope.capabilities:
            lo, hi = envelope.capabilities[k]
            if not (lo <= attr.base_value <= hi):
                return False
    return True


def reqmorph_deal(schema, envelope) -> bool:
    """ReqMorph: spec may flex within bounds. Needs range overlap."""
    if not price_acceptable(schema, envelope):
        return False
    for k, attr in schema.mutable.items():
        if k in envelope.capabilities:
            lo, hi = envelope.capabilities[k]
            if attr.upper_bound < lo or attr.lower_bound > hi:
                return False
    return True


# ── Experiment ─────────────────────────────────────────────────────────────

def run(n: int = 100, seed: int = 42):
    print("=" * 74)
    print("  ReqMorph vs Price-Only Baseline")
    print("  RANDOMIZED scenarios from real Karnataka tenders")
    print("=" * 74)

    df = load_real_tenders()
    stats = failure_statistics(df)
    cats = category_statistics(df)

    print(f"\n  Real dataset: {stats['total_tenders']:,} tenders")
    print(f"  Real failure/retry rate: {stats['total_failed_pct']}%")
    print(f"  GOODS failure rate: "
          f"{cats[cats['category']=='GOODS']['failure_pct'].iloc[0]}%")

    scenarios = generate_scenario_set(df, n=n, seed=seed)

    rm_deals = bl_deals = 0
    by_type = defaultdict(lambda: {"n": 0, "rm": 0, "bl": 0})

    for name, schema, envelope in scenarios:
        kind = classify(schema, envelope)
        rm = reqmorph_deal(schema, envelope)
        bl = baseline_deal(schema, envelope)
        rm_deals += rm
        bl_deals += bl
        by_type[kind]["n"] += 1
        by_type[kind]["rm"] += rm
        by_type[kind]["bl"] += bl

    print(f"\n  RESULTS ON {n} RANDOMIZED SCENARIOS")
    print("  " + "=" * 62)
    print(f"  {'Scenario type':<22}{'n':>5}{'ReqMorph':>12}{'Baseline':>12}{'Gain':>10}")
    print("  " + "-" * 62)

    order = ["feasible_at_ideal", "spec_blocked", "spec_impossible", "price_blocked"]
    for kind in order:
        d = by_type.get(kind)
        if not d or d["n"] == 0:
            continue
        gain = d["rm"] - d["bl"]
        print(f"  {kind:<22}{d['n']:>5}"
              f"{d['rm']:>8} ({d['rm']/d['n']*100:>3.0f}%)"
              f"{d['bl']:>8} ({d['bl']/d['n']*100:>3.0f}%)"
              f"{gain:>+10}")

    print("  " + "-" * 62)
    print(f"  {'OVERALL':<22}{n:>5}"
          f"{rm_deals:>8} ({rm_deals/n*100:>3.0f}%)"
          f"{bl_deals:>8} ({bl_deals/n*100:>3.0f}%)"
          f"{rm_deals-bl_deals:>+10}")

    lift = (rm_deals - bl_deals) / n * 100
    rel = ((rm_deals / bl_deals - 1) * 100) if bl_deals else float("inf")

    print(f"\n  Absolute deal-rate gain : +{lift:.1f} percentage points")
    if bl_deals:
        print(f"  Relative improvement     : +{rel:.0f}% more deals than baseline")

    print("\n  Honest reading:")
    print(f"    - ReqMorph does NOT reach 100%: it fails on the "
          f"{by_type['spec_impossible']['n']} scenarios where supplier")
    print(f"      capability lies entirely outside the buyer's bounds, and on")
    print(f"      the {by_type['price_blocked']['n']} where price, not spec, is the blocker.")
    print(f"    - The gain comes from the {by_type['spec_blocked']['n']} spec-blocked cases,")
    print(f"      which arose from sampling rather than being constructed.")
    print("=" * 74)

    payload = {
        "n_scenarios": n,
        "seed": seed,
        "data_source": {
            "name": "Karnataka Public Procurement Portal",
            "license": "ODbL 1.0",
            "records": stats["total_tenders"],
            "real_failure_pct": stats["total_failed_pct"],
        },
        "overall": {
            "reqmorph_deals": rm_deals,
            "baseline_deals": bl_deals,
            "reqmorph_pct": round(rm_deals / n * 100, 1),
            "baseline_pct": round(bl_deals / n * 100, 1),
            "absolute_gain_pp": round(lift, 1),
            "relative_gain_pct": round(rel, 1) if bl_deals else None,
        },
        "by_type": {k: dict(v) for k, v in by_type.items()},
    }
    with open("randomized_results.json", "w") as f:
        json.dump(payload, f, indent=2)
    print("\n  Saved to randomized_results.json")
    return payload


if __name__ == "__main__":
    run(n=100, seed=42)
