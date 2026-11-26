"""
reqmorph_ranking.py
===================
Stage 2 of ReqMorph: rank the NEGOTIATED packages.

Design decisions:
  1. Ranking happens AFTER negotiation. We score the deal actually reached,
     not the supplier's opening quote.
  2. The score is an EXPECTED-VALUE score: it reflects what was AGREED,
     not what has been delivered.
  3. Method is TOPSIS - deterministic, interpretable, reproducible.
     An LLM ranker is deliberately NOT used: LLM judges are documented to
     flip on identical inputs, which would confound the comparison.
  4. Two protections against a cheap supplier winning by conceding:
       (a) bounded weights - price cannot exceed a capped share
       (b) locked-attribute gate - any package violating a hard requirement
           is disqualified BEFORE scoring (a non-compensatory gate in front
           of a compensatory method)
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from reqmorph_schema import NegotiationResult, RequirementSchema


@dataclass
class RankedPackage:
    supplier_name: str
    topsis_score: float          # 0..1, higher is better
    rank: int                    # 1 = best; -1 if disqualified
    disqualified: bool
    package: Dict[str, float] = field(default_factory=dict)
    note: str = ""


# ── Weight handling ────────────────────────────────────────────────────────

def bound_weights(raw_weights: Dict[str, float],
                  price_cap: float = 0.40) -> Dict[str, float]:
    """
    Enforce that price cannot dominate. Excess above price_cap is
    redistributed proportionally across the other criteria, then all
    weights are normalised to sum to 1.
    """
    w = dict(raw_weights)
    if "price" in w and w["price"] > price_cap:
        excess = w["price"] - price_cap
        w["price"] = price_cap
        others = [k for k in w if k != "price"]
        total_others = sum(w[k] for k in others)
        if total_others > 0:
            for k in others:
                w[k] += excess * (w[k] / total_others)
    total = sum(w.values())
    return {k: v / total for k, v in w.items()}


# ── TOPSIS ─────────────────────────────────────────────────────────────────

def topsis_scores(packages: List[Dict[str, float]],
                  weights: Dict[str, float],
                  cost_criteria: List[str]) -> List[float]:
    """
    Classic TOPSIS closeness coefficient.
    cost_criteria are those where LOWER is better (price, lead time).
    Everything else is treated as a benefit criterion.
    """
    if not packages:
        return []

    criteria = list(weights.keys())
    matrix = [[float(p.get(c, 0.0)) for c in criteria] for p in packages]

    # Vector normalisation per column
    norms = []
    for j in range(len(criteria)):
        s = math.sqrt(sum(matrix[i][j] ** 2 for i in range(len(matrix))))
        norms.append(s if s > 0 else 1.0)

    weighted = [
        [(matrix[i][j] / norms[j]) * weights[criteria[j]]
         for j in range(len(criteria))]
        for i in range(len(matrix))
    ]

    ideal_best, ideal_worst = [], []
    for j, c in enumerate(criteria):
        col = [weighted[i][j] for i in range(len(weighted))]
        if c in cost_criteria:
            ideal_best.append(min(col))
            ideal_worst.append(max(col))
        else:
            ideal_best.append(max(col))
            ideal_worst.append(min(col))

    scores = []
    for i in range(len(weighted)):
        d_best = math.sqrt(sum((weighted[i][j] - ideal_best[j]) ** 2
                               for j in range(len(criteria))))
        d_worst = math.sqrt(sum((weighted[i][j] - ideal_worst[j]) ** 2
                                for j in range(len(criteria))))
        denom = d_best + d_worst
        scores.append(d_worst / denom if denom > 0 else 0.0)
    return scores


# ── End-to-end ranking of negotiated outcomes ──────────────────────────────

def rank_negotiated(
    results: List[NegotiationResult],
    schema: RequirementSchema,
    raw_weights: Dict[str, float],
    cost_criteria: Optional[List[str]] = None,
    price_cap: float = 0.40,
) -> List[RankedPackage]:
    """
    Rank several suppliers' NEGOTIATED outcomes for the same requirement.

    Steps:
      1. Drop negotiations that produced no deal.
      2. Disqualify packages violating a LOCKED attribute (non-compensatory).
      3. Bound the weights so price cannot dominate.
      4. Score the survivors with TOPSIS and assign ranks.
    """
    cost_criteria = cost_criteria or ["price", "delivery_days"]
    weights = bound_weights(raw_weights, price_cap=price_cap)

    meta: List[Dict] = []

    for res in results:
        name = res.scenario_name

        if not res.deal_reached or res.final_requirement is None:
            meta.append({"name": name, "dq": True,
                         "note": "no deal reached", "pkg": {}})
            continue

        # Locked-attribute gate: fail only on explicit contradiction
        violated = False
        for k, v in schema.locked.items():
            if k in res.final_requirement:
                if str(res.final_requirement[k]) != str(v):
                    violated = True
                    break
        if violated:
            meta.append({"name": name, "dq": True,
                         "note": "violated locked attribute", "pkg": {}})
            continue

        pkg: Dict[str, float] = {}
        ok = True
        for c in weights:
            if c == "price":
                pkg["price"] = float(res.final_price or schema.max_price)
            else:
                val = res.final_requirement.get(c)
                if val is None:
                    ok = False
                    break
                try:
                    pkg[c] = float(val)
                except (TypeError, ValueError):
                    ok = False
                    break
        if not ok:
            meta.append({"name": name, "dq": True,
                         "note": "incomplete package", "pkg": {}})
            continue

        meta.append({"name": name, "dq": False, "note": "", "pkg": pkg})

    survivors = [m["pkg"] for m in meta if not m["dq"]]
    scores = topsis_scores(survivors, weights, cost_criteria)

    ranked: List[RankedPackage] = []
    idx = 0
    for m in meta:
        if m["dq"]:
            ranked.append(RankedPackage(m["name"], 0.0, -1, True, {}, m["note"]))
        else:
            ranked.append(RankedPackage(m["name"], round(scores[idx], 4),
                                        0, False, m["pkg"], ""))
            idx += 1

    live = [r for r in ranked if not r.disqualified]
    live.sort(key=lambda r: r.topsis_score, reverse=True)
    for i, r in enumerate(live, start=1):
        r.rank = i

    return ranked


# ── Demonstration data (no API required) ──────────────────────────────────

def demo_inputs():
    """Illustrative Stage-2 inputs: one requirement, four negotiated packages.
    Used by the __main__ demo and by make_paper_assets.py (Table I)."""
    from reqmorph_schema import MutableAttribute

    schema = RequirementSchema(
        name="Corrosion-resistant components",
        locked={"compliance": "GOVT_TENDER_NORMS"},
        mutable={
            "quality_grade": MutableAttribute(8.0, 6.0, 8.0, "1-10"),
            "delivery_days": MutableAttribute(30.0, 30.0, 60.0, "days"),
        },
        target_price=500.0, max_price=650.0, quantity=1000,
    )
    results = [
        NegotiationResult("SupplierA", "reqmorph", True, 3, 550.0,
            {"compliance": "GOVT_TENDER_NORMS", "quality_grade": 8.0,
             "delivery_days": 30.0}, "deal"),
        NegotiationResult("SupplierB", "reqmorph", True, 4, 490.0,
            {"compliance": "GOVT_TENDER_NORMS", "quality_grade": 6.0,
             "delivery_days": 55.0}, "deal"),
        NegotiationResult("SupplierC", "reqmorph", True, 5, 620.0,
            {"compliance": "GOVT_TENDER_NORMS", "quality_grade": 8.0,
             "delivery_days": 32.0}, "deal"),
        NegotiationResult("SupplierD", "reqmorph", True, 2, 450.0,
            {"compliance": "NONE", "quality_grade": 7.0,
             "delivery_days": 40.0}, "deal"),
    ]
    raw_weights = {"price": 0.55, "quality_grade": 0.25, "delivery_days": 0.20}
    return schema, results, raw_weights


if __name__ == "__main__":
    schema, results, raw = demo_inputs()

    print("=" * 68)
    print("  ReqMorph Stage 2 - TOPSIS ranking of negotiated packages")
    print("=" * 68)

    print("\n  Raw weights (price deliberately set high):")
    for k, v in raw.items():
        print(f"    {k:<16}{v}")

    bw = bound_weights(raw, price_cap=0.40)
    print("\n  After bounding (price capped at 0.40, rest renormalised):")
    for k, v in bw.items():
        print(f"    {k:<16}{v:.3f}")

    ranked = rank_negotiated(results, schema, raw)

    print(f"\n  {'Supplier':<12}{'Score':<10}{'Rank':<7}{'Detail'}")
    print("  " + "-" * 60)
    for r in sorted(ranked, key=lambda x: (x.disqualified, x.rank)):
        if r.disqualified:
            print(f"  {r.supplier_name:<12}{'-':<10}{'DQ':<7}{r.note}")
        else:
            print(f"  {r.supplier_name:<12}{r.topsis_score:<10}{r.rank:<7}"
                  f"price {r.package['price']:.0f}, "
                  f"quality {r.package['quality_grade']:.0f}, "
                  f"delivery {r.package['delivery_days']:.0f}d")

    print("\n  Observations:")
    print("    - SupplierD is cheapest (450) but DISQUALIFIED: it violates the")
    print("      locked compliance attribute. Price cannot buy back a hard")
    print("      requirement.")
    print("    - SupplierB is next cheapest (490) but does not win: the price")
    print("      weight is capped and its quality and delivery are weakest.")
    print("    - The winner balances all criteria, not price alone.")
    print("=" * 68)
