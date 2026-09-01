from reqmorph.capability import CapabilityEnvelope
from reqmorph.schema import MutationBound, RequirementAttribute, RequirementSchema


def make_envelope() -> CapabilityEnvelope:
    return CapabilityEnvelope(
        supplier_id="s1",
        tier=1,
        category="electronics_subassembly",
        spec_ranges={"tolerance_mm": (0.05, 0.2), "lead_time_days": (10, 30)},
        nominal_spec={"tolerance_mm": 0.05, "lead_time_days": 10},
        categorical_options={"material_grade": frozenset({"A", "B"})},
        base_cost=10_000.0,
        cost_sensitivity={"tolerance_mm": -1000.0, "lead_time_days": -50.0},
        base_lead_time_days=10.0,
        lead_time_sensitivity={"tolerance_mm": 0.0, "lead_time_days": 0.0},
        categorical_cost_delta={"material_grade": {"B": -500.0}},
    )


def make_requirement(tolerance=0.05, lead_time=10, material="A") -> RequirementSchema:
    attrs = [
        RequirementAttribute(name="tolerance_mm", value=tolerance, bound=MutationBound(min_value=0.05, max_value=0.2)),
        RequirementAttribute(name="lead_time_days", value=lead_time, bound=MutationBound(min_value=10, max_value=30)),
        RequirementAttribute(
            name="material_grade", value=material, bound=MutationBound(allowed_values=frozenset({"A", "B"}))
        ),
    ]
    return RequirementSchema.build("item", "electronics_subassembly", attrs)


def test_quote_at_nominal_spec_equals_base_cost():
    envelope = make_envelope()
    quote = envelope.quote(make_requirement())
    assert quote.feasible
    assert quote.cost == 10_000.0


def test_looser_tolerance_reduces_cost():
    envelope = make_envelope()
    quote = envelope.quote(make_requirement(tolerance=0.1))
    assert quote.feasible
    assert quote.cost < 10_000.0


def test_out_of_range_spec_is_infeasible():
    envelope = make_envelope()
    quote = envelope.quote(make_requirement(tolerance=0.5))
    assert not quote.feasible
    assert "tolerance_mm" in quote.violated_attributes


def test_categorical_cost_delta_applies():
    envelope = make_envelope()
    quote = envelope.quote(make_requirement(material="B"))
    assert quote.cost == 9_500.0


def test_market_multiplier_scales_cost_and_lead_time():
    envelope = make_envelope()
    envelope.apply_market_state(cost_multiplier=1.2, lead_time_multiplier=1.5)
    quote = envelope.quote(make_requirement())
    assert quote.cost == 12_000.0
    assert quote.lead_time_days == 15.0
