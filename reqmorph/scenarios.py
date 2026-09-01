"""Procurement scenario generator.

Builds buyer-Tier-1 negotiation scenarios in the three categories the
project is scoped to (Slide 7 — non-safety-critical, semi-custom
procurement): electronics sub-assemblies, packaging, and specialty
materials. Each scenario pairs a ``RequirementSchema`` (with mutable and
locked/flagged attributes) with a ``CapabilityEnvelope`` for the quoting
supplier, and a buyer budget. Budgets are drawn so that, across a batch,
some scenarios are affordable at the original spec (baseline succeeds) and
some are not (baseline fails; only mutation can recover them) — this
variance is what the deal-recovery-rate metric in ``reqmorph.evaluate``
measures.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reqmorph.capability import CapabilityEnvelope
from reqmorph.schema import MutationBound, RequirementAttribute, RequirementSchema

CATEGORIES = ("electronics_subassembly", "packaging", "specialty_materials")

_CATEGORY_PARAMS = {
    "electronics_subassembly": dict(
        nominal_tolerance_mm=0.05,
        nominal_lead_time_days=21.0,
        nominal_quantity=5000.0,
        base_cost=42_000.0,
        tolerance_cost_per_mm=-9_000.0,  # looser tolerance -> cheaper
        lead_time_cost_per_day=-260.0,  # more lead time -> cheaper
        quantity_cost_per_unit=6.4,
        material_grades=("IPC Class 3 alloy", "IPC Class 2 alloy"),
        material_cost_delta={"IPC Class 2 alloy": -3_200.0},
        certification="IPC-A-610 Rev G",
    ),
    "packaging": dict(
        nominal_tolerance_mm=0.30,
        nominal_lead_time_days=14.0,
        nominal_quantity=20_000.0,
        base_cost=18_000.0,
        tolerance_cost_per_mm=-1_800.0,
        lead_time_cost_per_day=-120.0,
        quantity_cost_per_unit=0.55,
        material_grades=("virgin recycled-30 board", "recycled-70 board"),
        material_cost_delta={"recycled-70 board": -1_100.0},
        certification="ISTA 3A transit rating",
    ),
    "specialty_materials": dict(
        nominal_tolerance_mm=0.02,
        nominal_lead_time_days=30.0,
        nominal_quantity=1_200.0,
        base_cost=65_000.0,
        tolerance_cost_per_mm=-22_000.0,
        lead_time_cost_per_day=-410.0,
        quantity_cost_per_unit=28.0,
        material_grades=("aerospace-grade composite", "industrial-grade composite"),
        material_cost_delta={"industrial-grade composite": -9_500.0},
        certification="AS9100 material traceability",
    ),
}


@dataclass
class Scenario:
    scenario_id: str
    category: str
    requirement: RequirementSchema
    envelope: CapabilityEnvelope
    buyer_max_budget: float


def _build_requirement(category: str, params: dict) -> RequirementSchema:
    tol = params["nominal_tolerance_mm"]
    lead = params["nominal_lead_time_days"]
    qty = params["nominal_quantity"]
    attrs = [
        RequirementAttribute(
            name="tolerance_mm",
            value=tol,
            unit="mm",
            bound=MutationBound(min_value=tol, max_value=tol * 4, max_step=tol * 4),
        ),
        RequirementAttribute(
            name="lead_time_days",
            value=lead,
            unit="days",
            bound=MutationBound(min_value=lead, max_value=lead * 2.5, max_step=lead * 2.5),
        ),
        RequirementAttribute(
            name="quantity",
            value=qty,
            unit="units",
            bound=MutationBound(min_value=qty * 0.5, max_value=qty, max_step=qty * 0.5),
        ),
        RequirementAttribute(
            name="material_grade",
            value=params["material_grades"][0],
            flagged_sensitive=True,
            bound=MutationBound(allowed_values=frozenset(params["material_grades"])),
        ),
        RequirementAttribute(
            name="certification",
            value=params["certification"],
            locked=True,
        ),
    ]
    return RequirementSchema.build(item_id=f"{category}_item", category=category, attrs=attrs)


def _build_envelope(category: str, params: dict, supplier_id: str) -> CapabilityEnvelope:
    tol, lead, qty = params["nominal_tolerance_mm"], params["nominal_lead_time_days"], params["nominal_quantity"]
    return CapabilityEnvelope(
        supplier_id=supplier_id,
        tier=1,
        category=category,
        spec_ranges={
            "tolerance_mm": (tol, tol * 4),
            "lead_time_days": (lead, lead * 2.5),
            "quantity": (qty * 0.5, qty),
        },
        nominal_spec={"tolerance_mm": tol, "lead_time_days": lead, "quantity": qty},
        categorical_options={"material_grade": frozenset(params["material_grades"])},
        base_cost=params["base_cost"],
        cost_sensitivity={
            "tolerance_mm": params["tolerance_cost_per_mm"],
            "lead_time_days": params["lead_time_cost_per_day"],
            "quantity": params["quantity_cost_per_unit"],
        },
        base_lead_time_days=lead,
        lead_time_sensitivity={"tolerance_mm": -0.5, "lead_time_days": 0.0, "quantity": 0.01},
        categorical_cost_delta={"material_grade": params["material_cost_delta"]},
    )


def generate_scenarios(n: int, seed: int = 0) -> list[Scenario]:
    """Generate ``n`` scenarios spread evenly across the three categories.

    Buyer budgets are sampled around the base cost so roughly half the
    batch starts out unaffordable at the original spec, giving both
    baseline-succeeds and baseline-fails cases to compare recovery on.
    """
    rng = np.random.default_rng(seed)
    scenarios: list[Scenario] = []
    for i in range(n):
        category = CATEGORIES[i % len(CATEGORIES)]
        params = _CATEGORY_PARAMS[category]
        requirement = _build_requirement(category, params)
        envelope = _build_envelope(category, params, supplier_id=f"{category}_tier1_supplier_{i}")
        budget_factor = rng.uniform(0.80, 1.15)
        buyer_max_budget = round(params["base_cost"] * budget_factor, 2)
        scenarios.append(
            Scenario(
                scenario_id=f"{category}_{i:03d}",
                category=category,
                requirement=requirement,
                envelope=envelope,
                buyer_max_budget=buyer_max_budget,
            )
        )
    return scenarios
