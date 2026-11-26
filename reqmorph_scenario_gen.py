"""
reqmorph_scenario_gen.py
========================
Randomized scenario generation.

WHY THIS EXISTS
---------------
The earlier scenario set hand-constructed every spec-blocked case so that
the supplier's capability range ALWAYS overlapped the buyer's acceptable
bounds. ReqMorph therefore recovered 10/10 by construction — a circular
result that does not demonstrate anything.

Here, supplier capabilities are SAMPLED from distributions. Overlap with
the buyer's mutable bounds is an emergent property, not a guarantee:
  • sometimes the supplier can meet the ideal spec      → both succeed
  • sometimes it overlaps only the relaxed bounds       → ReqMorph only
  • sometimes it is entirely outside the bounds         → both fail
  • sometimes price alone blocks the deal               → both fail

This makes the comparison honest and the deal-recovery rate meaningful.
"""

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd

from reqmorph_schema import CapabilityEnvelope, MutableAttribute, RequirementSchema
from reqmorph_real_data import load_real_tenders, sample_real_tenders, RealTenderRecord


# ── Configuration of the generating distributions ──────────────────────────

@dataclass
class GeneratorConfig:
    """
    Parameters of the sampling distributions.
    These are modelling assumptions and are reported in the paper.
    """
    # Buyer's willingness to relax the ideal spec (fraction of the ideal)
    relax_floor_min: float = 0.60     # at most, will accept 60% of ideal
    relax_floor_max: float = 0.90     # at least, will accept 90% of ideal

    # Supplier capability ceiling, relative to the buyer's IDEAL spec value
    # Centred slightly below 1.0 so that "cannot meet the ideal" is common
    cap_ceiling_mean: float = 0.95
    cap_ceiling_sd: float = 0.22
    cap_ceiling_min: float = 0.40
    cap_ceiling_max: float = 1.35

    # Width of the supplier's capability band (fraction of its ceiling)
    cap_width_min: float = 0.15
    cap_width_max: float = 0.45

    # Supplier minimum price, relative to the buyer's TARGET unit price
    price_min_mean: float = 1.02
    price_min_sd: float = 0.18
    price_min_floor: float = 0.70
    price_min_cap: float = 1.60

    # Buyer's walk-away price, as a multiple of target
    buyer_max_multiplier: float = 1.30


CFG = GeneratorConfig()


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


# ── Scenario generation ────────────────────────────────────────────────────

def generate_scenario(
    record: RealTenderRecord,
    rng: random.Random,
    scenario_id: str,
    cfg: GeneratorConfig = CFG,
) -> Tuple[str, RequirementSchema, CapabilityEnvelope]:
    """
    Build ONE scenario from a real tender, with the supplier's capabilities
    and prices SAMPLED rather than hand-set.
    """
    assumed_qty = 1000
    unit_target = max(round(record.estimated_value / assumed_qty, 2), 10.0)
    unit_max = round(unit_target * cfg.buyer_max_multiplier, 2)

    # ── Buyer side: ideal spec is fixed at 8/10; the FLOOR is sampled ──
    ideal_quality = 8.0
    floor_frac = rng.uniform(cfg.relax_floor_min, cfg.relax_floor_max)
    quality_floor = round(ideal_quality * floor_frac, 2)

    ideal_delivery = 30.0
    delivery_ceiling = round(ideal_delivery * rng.uniform(1.2, 2.2), 1)

    schema = RequirementSchema(
        name=record.title,
        locked={
            "category": record.category,
            "compliance": "GOVT_TENDER_NORMS",
        },
        mutable={
            "quality_grade": MutableAttribute(
                ideal_quality, quality_floor, ideal_quality, "1-10",
                "Overall quality/spec grade"),
            "delivery_days": MutableAttribute(
                ideal_delivery, ideal_delivery, delivery_ceiling, "days",
                "Acceptable delivery window"),
        },
        target_price=unit_target,
        max_price=unit_max,
        quantity=assumed_qty,
    )

    # ── Supplier side: capability SAMPLED, overlap not guaranteed ──────
    ceiling_frac = _clamp(
        rng.gauss(cfg.cap_ceiling_mean, cfg.cap_ceiling_sd),
        cfg.cap_ceiling_min, cfg.cap_ceiling_max)
    cap_ceiling = round(ideal_quality * ceiling_frac, 2)
    cap_width = cap_ceiling * rng.uniform(cfg.cap_width_min, cfg.cap_width_max)
    cap_floor = round(max(1.0, cap_ceiling - cap_width), 2)

    # Delivery capability
    del_low = round(ideal_delivery * rng.uniform(0.7, 1.3), 1)
    del_high = round(del_low + ideal_delivery * rng.uniform(0.3, 1.2), 1)

    price_frac = _clamp(
        rng.gauss(cfg.price_min_mean, cfg.price_min_sd),
        cfg.price_min_floor, cfg.price_min_cap)
    supplier_min = round(unit_target * price_frac, 2)

    envelope = CapabilityEnvelope(
        supplier_name=f"Supplier_{scenario_id}",
        capabilities={
            "quality_grade": (cap_floor, cap_ceiling),
            "delivery_days": (del_low, del_high),
        },
        min_price=supplier_min,
        target_price=round(supplier_min * 1.12, 2),
        max_capacity=assumed_qty * 3,
        certifications=["GOVT_TENDER_NORMS"],
    )

    name = f"S{scenario_id}_{record.tender_number[:16]}"
    return (name, schema, envelope)


def generate_scenario_set(
    df: pd.DataFrame,
    n: int = 100,
    seed: int = 42,
    cfg: GeneratorConfig = CFG,
) -> List[Tuple[str, RequirementSchema, CapabilityEnvelope]]:
    """
    Generate n scenarios from n distinct real tenders.
    No group labels — whether a scenario is spec-blocked, price-blocked,
    or impossible is an EMERGENT property, classified afterwards.
    """
    rng = random.Random(seed)
    records = sample_real_tenders(df, category="GOODS", n=n, seed=seed)

    scenarios = []
    for i, rec in enumerate(records, start=1):
        scenarios.append(generate_scenario(rec, rng, f"{i:03d}", cfg))
    return scenarios


# ── Post-hoc classification (what KIND of scenario did we get?) ────────────

def classify(schema: RequirementSchema, env: CapabilityEnvelope) -> str:
    """
    Classify a generated scenario AFTER the fact.

      feasible_at_ideal : supplier can meet the ideal spec → both protocols work
      spec_blocked      : supplier misses ideal but overlaps relaxed bounds
                          → only ReqMorph can recover
      spec_impossible   : no overlap at all → neither protocol works
      price_blocked     : spec is fine but supplier's min price > buyer's max
    """
    # Price feasibility first
    price_ok = env.min_price <= schema.max_price

    meets_ideal = True
    overlaps_bounds = True
    for k, attr in schema.mutable.items():
        if k not in env.capabilities:
            continue
        lo, hi = env.capabilities[k]
        if not (lo <= attr.base_value <= hi):
            meets_ideal = False
        if attr.upper_bound < lo or attr.lower_bound > hi:
            overlaps_bounds = False

    if not price_ok:
        return "price_blocked"
    if meets_ideal:
        return "feasible_at_ideal"
    if overlaps_bounds:
        return "spec_blocked"
    return "spec_impossible"


def scenario_distribution(scenarios) -> Dict[str, int]:
    """Count how many scenarios of each kind the generator produced."""
    counts: Dict[str, int] = {}
    for _, schema, env in scenarios:
        kind = classify(schema, env)
        counts[kind] = counts.get(kind, 0) + 1
    return counts


if __name__ == "__main__":
    print("=" * 70)
    print("  Randomized Scenario Generation — distribution check")
    print("=" * 70)

    df = load_real_tenders()
    scenarios = generate_scenario_set(df, n=100, seed=42)

    dist = scenario_distribution(scenarios)
    total = sum(dist.values())

    print(f"\n  Generated {total} scenarios from real tenders.\n")
    print(f"  {'Scenario type':<22}{'Count':>8}{'Share':>10}")
    print("  " + "-" * 40)
    order = ["feasible_at_ideal", "spec_blocked", "spec_impossible", "price_blocked"]
    for k in order:
        c = dist.get(k, 0)
        print(f"  {k:<22}{c:>8}{c/total*100:>9.1f}%")

    print("\n  Interpretation:")
    print("    feasible_at_ideal → both protocols should succeed")
    print("    spec_blocked      → ONLY ReqMorph should succeed")
    print("    spec_impossible   → NEITHER should succeed")
    print("    price_blocked     → neither (price, not spec, is the blocker)")
    print("=" * 70)
