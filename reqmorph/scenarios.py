"""Sample negotiation scenarios used for the single-tier testbed and evaluation.

Scope follows Slide 7 of the project brief: non-safety-critical, semi-custom
procurement categories where bounded spec flexibility is commercially
acceptable (electronics sub-assemblies, packaging, specialty materials).

Each scenario ships two supplier market states -- "calm" and "shocked" -- so
the evaluation can measure *deal recovery*: whether a requirement-mutable
buyer closes a deal under a market shock that a fixed-spec (baseline) buyer
cannot. The shock is a static multiplier applied once at scenario setup,
not a continuously-updating feed -- see PROGRESS.md for why that's still
future work rather than done.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from reqmorph.capability import AttributeCapability, SupplierCapabilityEnvelope
from reqmorph.guardrail import ApprovalGate
from reqmorph.policy import BuyerParams
from reqmorph.schema import Requirement, RequirementAttribute


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    category: str
    requirement: Requirement
    mutable_buyer_params: BuyerParams
    baseline_buyer_params: BuyerParams
    calm_capability: SupplierCapabilityEnvelope
    shocked_capability: SupplierCapabilityEnvelope
    approval_gate: ApprovalGate


def _make_scenario(
    *,
    scenario_id: str,
    category: str,
    flex_attr: str,
    flex_unit: str,
    ideal_value: float,
    loose_value: float,
    sensitive_attr: str,
    sensitive_allowed: tuple[str, str],
    quantity: int,
    ideal_price: float,
    reservation_price: float,
    ideal_lead_time: float,
    reservation_lead_time: float,
    base_price: float,
    min_price: float,
    base_lead_time: float,
    max_lead_time: float,
    cost_slope: float,
    lead_time_slope: float,
    shock_multiplier: float,
) -> Scenario:
    requirement = Requirement(
        requirement_id=f"{scenario_id}-req",
        category=category,
        attributes={
            flex_attr: RequirementAttribute(
                name=flex_attr,
                value=ideal_value,
                unit=flex_unit,
                mutable=True,
                min_value=min(ideal_value, loose_value),
                max_value=max(ideal_value, loose_value),
            ),
            "material_grade": RequirementAttribute(
                name="material_grade", value="A", mutable=False
            ),
            sensitive_attr: RequirementAttribute(
                name=sensitive_attr,
                value=sensitive_allowed[0],
                mutable=True,
                allowed_values=sensitive_allowed,
                compliance_sensitive=True,
            ),
        },
    )
    mutable_params = BuyerParams(
        ideal_price=ideal_price,
        reservation_price=reservation_price,
        ideal_lead_time_days=ideal_lead_time,
        reservation_lead_time_days=reservation_lead_time,
        quantity=quantity,
        mutation_priority=(sensitive_attr, flex_attr),
        allow_mutation=True,
        ideal_snapshot=requirement.snapshot(),
    )
    baseline_params = replace(mutable_params, allow_mutation=False, mutation_priority=())

    calm = SupplierCapabilityEnvelope(
        supplier_id=f"{scenario_id}-supplier",
        base_price=base_price,
        base_lead_time_days=base_lead_time,
        min_price=min_price,
        max_lead_time_days=max_lead_time,
        attribute_capabilities={
            flex_attr: AttributeCapability(
                name=flex_attr,
                min_value=min(ideal_value, loose_value),
                max_value=max(ideal_value, loose_value),
                preferred_value=loose_value,
                cost_slope=cost_slope,
                lead_time_slope=lead_time_slope,
            )
        },
    )
    shocked = replace(
        calm,
        base_price=base_price * shock_multiplier,
        min_price=min_price * shock_multiplier,
        base_lead_time_days=base_lead_time * 1.15,
    )

    return Scenario(
        scenario_id=scenario_id,
        category=category,
        requirement=requirement,
        mutable_buyer_params=mutable_params,
        baseline_buyer_params=baseline_params,
        calm_capability=calm,
        shocked_capability=shocked,
        approval_gate=ApprovalGate(pre_approved=frozenset()),
    )


def electronics_subassembly() -> Scenario:
    return _make_scenario(
        scenario_id="electronics_subassembly",
        category="electronics_subassembly",
        flex_attr="tolerance_percent",
        flex_unit="%",
        ideal_value=1.0,
        loose_value=3.0,
        sensitive_attr="rohs_compliance_level",
        sensitive_allowed=("standard", "enhanced"),
        quantity=500,
        ideal_price=15.0,
        reservation_price=19.0,
        ideal_lead_time=21,
        reservation_lead_time=30,
        base_price=14.0,
        min_price=11.0,
        base_lead_time=20,
        max_lead_time=35,
        cost_slope=0.12,
        lead_time_slope=1.0,
        shock_multiplier=1.35,
    )


def packaging() -> Scenario:
    return _make_scenario(
        scenario_id="packaging",
        category="packaging",
        flex_attr="recycled_content_percent",
        flex_unit="%",
        ideal_value=80.0,
        loose_value=30.0,
        sensitive_attr="food_contact_certification",
        sensitive_allowed=("standard", "enhanced"),
        quantity=20000,
        ideal_price=0.42,
        reservation_price=0.60,
        ideal_lead_time=14,
        reservation_lead_time=21,
        base_price=0.38,
        min_price=0.30,
        base_lead_time=12,
        max_lead_time=25,
        cost_slope=0.010,
        lead_time_slope=0.05,
        shock_multiplier=1.40,
    )


def specialty_material() -> Scenario:
    return _make_scenario(
        scenario_id="specialty_material",
        category="specialty_material",
        flex_attr="purity_percent",
        flex_unit="%",
        ideal_value=99.5,
        loose_value=97.0,
        sensitive_attr="hazmat_classification",
        sensitive_allowed=("standard", "restricted"),
        quantity=2000,
        ideal_price=8.0,
        reservation_price=11.5,
        ideal_lead_time=25,
        reservation_lead_time=40,
        base_price=7.2,
        min_price=5.8,
        base_lead_time=22,
        max_lead_time=45,
        cost_slope=0.18,
        lead_time_slope=1.4,
        shock_multiplier=1.7,
    )


def all_scenarios() -> list[Scenario]:
    return [electronics_subassembly(), packaging(), specialty_material()]
