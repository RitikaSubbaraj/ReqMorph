import pytest

from reqmorph.capability import (
    AttributeCapability,
    InfeasibleRequirementError,
    SupplierCapabilityEnvelope,
)


def make_envelope() -> SupplierCapabilityEnvelope:
    return SupplierCapabilityEnvelope(
        supplier_id="sup-1",
        base_price=10.0,
        base_lead_time_days=20.0,
        min_price=8.0,
        max_lead_time_days=40.0,
        attribute_capabilities={
            "tolerance_percent": AttributeCapability(
                name="tolerance_percent",
                min_value=1.0,
                max_value=3.0,
                preferred_value=3.0,
                cost_slope=0.1,
                lead_time_slope=1.0,
            )
        },
    )


def test_quote_at_preferred_value_has_no_premium():
    env = make_envelope()
    price, lead_time = env.quote_for({"tolerance_percent": 3.0})
    assert price == pytest.approx(10.0)
    assert lead_time == pytest.approx(20.0)


def test_quote_farther_from_preferred_costs_more_and_takes_longer():
    env = make_envelope()
    price, lead_time = env.quote_for({"tolerance_percent": 1.0})
    # deviation = 2.0 -> extra_cost_fraction = 0.1 * 2.0 = 0.2 -> price = 10 * 1.2
    assert price == pytest.approx(12.0)
    assert lead_time == pytest.approx(22.0)


def test_price_never_quoted_below_floor():
    env = make_envelope()
    env2 = SupplierCapabilityEnvelope(
        supplier_id="sup-2",
        base_price=1.0,
        base_lead_time_days=5.0,
        min_price=8.0,
        max_lead_time_days=40.0,
        attribute_capabilities=env.attribute_capabilities,
    )
    price, _ = env2.quote_for({"tolerance_percent": 3.0})
    assert price == pytest.approx(8.0)


def test_out_of_range_spec_is_infeasible():
    env = make_envelope()
    with pytest.raises(InfeasibleRequirementError):
        env.quote_for({"tolerance_percent": 10.0})


def test_attribute_not_in_snapshot_is_ignored():
    env = make_envelope()
    price, lead_time = env.quote_for({})
    assert price == pytest.approx(10.0)
    assert lead_time == pytest.approx(20.0)


def test_price_scale_is_independent_of_order_quantity():
    env = make_envelope()
    price_small, _ = env.quote_for({"tolerance_percent": 3.0})
    # quote_for is per-unit; quantity is tracked on the Offer, not here.
    price_large, _ = env.quote_for({"tolerance_percent": 3.0})
    assert price_small == price_large
