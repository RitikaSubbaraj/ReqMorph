import pytest

from reqmorph.capability import AttributeCapability, SupplierCapabilityEnvelope
from reqmorph.guardrail import ApprovalGate, RequiresHumanApprovalError
from reqmorph.offer import Offer
from reqmorph.policy import (
    BuyerParams,
    SupplierParams,
    buyer_opening_offer,
    buyer_respond,
    concession_fraction,
    supplier_respond,
)
from reqmorph.schema import Requirement, RequirementAttribute


def make_requirement() -> Requirement:
    return Requirement(
        requirement_id="req-1",
        category="test",
        attributes={
            "tolerance_percent": RequirementAttribute(
                name="tolerance_percent",
                value=1.0,
                mutable=True,
                min_value=1.0,
                max_value=3.0,
            ),
            "coating": RequirementAttribute(
                name="coating",
                value="standard",
                mutable=True,
                allowed_values=("standard", "enhanced"),
                compliance_sensitive=True,
            ),
        },
    )


def make_buyer_params(allow_mutation=True, mutation_priority=("coating", "tolerance_percent")) -> BuyerParams:
    req = make_requirement()
    return BuyerParams(
        ideal_price=10.0,
        reservation_price=20.0,
        ideal_lead_time_days=10,
        reservation_lead_time_days=20,
        quantity=100,
        mutation_priority=mutation_priority,
        allow_mutation=allow_mutation,
        ideal_snapshot=req.snapshot(),
    )


def test_concession_fraction_is_monotonic_and_bounded():
    values = [concession_fraction(r, 10) for r in range(0, 11)]
    assert values[0] == 0.0
    assert values[-1] == 1.0
    assert all(b >= a for a, b in zip(values, values[1:]))


def test_buyer_opening_offer_uses_ideal_terms():
    req = make_requirement()
    params = make_buyer_params()
    offer = buyer_opening_offer(req, params)
    assert offer.price == params.ideal_price
    assert offer.lead_time_days == params.ideal_lead_time_days
    assert offer.requirement_snapshot == req.snapshot()


def test_buyer_accepts_offer_within_reservation_and_matching_spec():
    req = make_requirement()
    params = make_buyer_params()
    incoming = Offer(1, "supplier", req.snapshot(), price=11.0, quantity=100, lead_time_days=10)
    decision, counter, new_req = buyer_respond(req, params, incoming, round_number=1, max_rounds=10)
    assert decision == "accept"
    assert counter is None


def test_buyer_rejects_offer_with_mutated_spec_it_never_proposed():
    req = make_requirement()
    params = make_buyer_params()
    bad_snapshot = dict(req.snapshot())
    bad_snapshot["tolerance_percent"] = 3.0  # supplier trying to sneak in a spec change
    incoming = Offer(1, "supplier", bad_snapshot, price=11.0, quantity=100, lead_time_days=10)
    decision, counter, _ = buyer_respond(req, params, incoming, round_number=1, max_rounds=10)
    assert decision == "counter"


def test_buyer_relaxes_mutable_attribute_when_price_gap_persists():
    req = make_requirement()
    params = make_buyer_params()
    # Supplier keeps quoting way above the buyer's counters for several rounds.
    req_state = req
    for round_number in range(1, 5):
        incoming = Offer(round_number, "supplier", req_state.snapshot(), price=100.0, quantity=100, lead_time_days=10)
        decision, counter, req_state = buyer_respond(req_state, params, incoming, round_number, max_rounds=10)
        assert decision == "counter"
    # after a few stalled rounds, tolerance_percent should have moved off its ideal value
    assert req_state.attributes["tolerance_percent"].value > 1.0


def test_buyer_never_mutates_when_allow_mutation_is_false():
    req = make_requirement()
    params = make_buyer_params(allow_mutation=False)
    req_state = req
    for round_number in range(1, 6):
        incoming = Offer(round_number, "supplier", req_state.snapshot(), price=100.0, quantity=100, lead_time_days=10)
        decision, counter, req_state = buyer_respond(req_state, params, incoming, round_number, max_rounds=10)
    assert req_state.snapshot() == req.snapshot()


def test_compliance_sensitive_attribute_is_skipped_without_approval():
    req = make_requirement()
    params = make_buyer_params(mutation_priority=("coating",))
    gate = ApprovalGate()  # nothing pre-approved, no callback
    req_state = req
    for round_number in range(1, 5):
        incoming = Offer(round_number, "supplier", req_state.snapshot(), price=100.0, quantity=100, lead_time_days=10)
        decision, counter, req_state = buyer_respond(
            req_state, params, incoming, round_number, max_rounds=10, approval_gate=gate
        )
    # 'coating' is the only attribute in mutation_priority and is compliance-sensitive:
    # it must never be auto-mutated without approval.
    assert req_state.attributes["coating"].value == "standard"


def test_approval_gate_raises_directly_when_checked_outside_policy():
    req = make_requirement()
    gate = ApprovalGate()
    with pytest.raises(RequiresHumanApprovalError):
        gate.check(req, "coating", "enhanced")


def test_supplier_accepts_when_offer_meets_floor_and_lead_time():
    env = SupplierCapabilityEnvelope(
        supplier_id="s",
        base_price=10.0,
        base_lead_time_days=10.0,
        min_price=8.0,
        max_lead_time_days=20.0,
        attribute_capabilities={},
    )
    incoming = Offer(5, "buyer", {}, price=15.0, quantity=10, lead_time_days=10.0)
    decision, counter = supplier_respond(env, incoming, round_number=5, max_rounds=10, params=SupplierParams())
    assert decision == "accept"
    assert counter is None


def test_supplier_walks_away_when_requirement_infeasible():
    env = SupplierCapabilityEnvelope(
        supplier_id="s",
        base_price=10.0,
        base_lead_time_days=10.0,
        min_price=8.0,
        max_lead_time_days=20.0,
        attribute_capabilities={
            "tolerance_percent": AttributeCapability(
                name="tolerance_percent", min_value=1.0, max_value=3.0, preferred_value=3.0
            )
        },
    )
    incoming = Offer(1, "buyer", {"tolerance_percent": 10.0}, price=100.0, quantity=10, lead_time_days=10.0)
    decision, counter = supplier_respond(env, incoming, round_number=1, max_rounds=10, params=SupplierParams())
    assert decision == "walk_away"
    assert counter is None
