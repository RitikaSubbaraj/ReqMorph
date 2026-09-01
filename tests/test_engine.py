from reqmorph.agents import BuyerAgent, SupplierAgent
from reqmorph.capability import AttributeCapability, SupplierCapabilityEnvelope
from reqmorph.engine import NegotiationEngine, Outcome
from reqmorph.policy import BuyerParams
from reqmorph.schema import Requirement, RequirementAttribute


def make_requirement() -> Requirement:
    return Requirement(
        requirement_id="req-1",
        category="test",
        attributes={
            "tolerance_percent": RequirementAttribute(
                name="tolerance_percent", value=1.0, mutable=True, min_value=1.0, max_value=3.0
            ),
        },
    )


def make_easy_scenario():
    req = make_requirement()
    buyer_params = BuyerParams(
        ideal_price=10.0,
        reservation_price=13.0,
        ideal_lead_time_days=10,
        reservation_lead_time_days=15,
        quantity=100,
        mutation_priority=("tolerance_percent",),
        allow_mutation=True,
        ideal_snapshot=req.snapshot(),
    )
    capability = SupplierCapabilityEnvelope(
        supplier_id="sup",
        base_price=11.0,
        base_lead_time_days=8.0,
        min_price=9.0,
        max_lead_time_days=20.0,
        attribute_capabilities={
            "tolerance_percent": AttributeCapability(
                name="tolerance_percent", min_value=1.0, max_value=3.0, preferred_value=3.0, cost_slope=0.05
            )
        },
    )
    buyer = BuyerAgent(agent_id="buyer", requirement=req, params=buyer_params)
    supplier = SupplierAgent(agent_id="supplier", capability=capability)
    return buyer, supplier


def make_impossible_scenario():
    req = make_requirement()
    buyer_params = BuyerParams(
        ideal_price=1.0,
        reservation_price=1.5,
        ideal_lead_time_days=5,
        reservation_lead_time_days=6,
        quantity=10,
        mutation_priority=(),
        allow_mutation=False,
        ideal_snapshot=req.snapshot(),
    )
    capability = SupplierCapabilityEnvelope(
        supplier_id="sup",
        base_price=100.0,
        base_lead_time_days=8.0,
        min_price=90.0,
        max_lead_time_days=20.0,
        attribute_capabilities={},
    )
    buyer = BuyerAgent(agent_id="buyer", requirement=req, params=buyer_params)
    supplier = SupplierAgent(agent_id="supplier", capability=capability)
    return buyer, supplier


def test_negotiation_reaches_deal_when_zone_of_agreement_exists():
    buyer, supplier = make_easy_scenario()
    engine = NegotiationEngine(scenario_id="easy", buyer=buyer, supplier=supplier, max_rounds=12)
    result = engine.run()
    assert result.deal_reached
    assert result.outcome == Outcome.DEAL
    assert result.final_offer is not None
    assert result.rounds_used <= 12
    assert len(result.transcript) >= 2


def test_negotiation_fails_when_reservation_prices_never_overlap():
    buyer, supplier = make_impossible_scenario()
    engine = NegotiationEngine(scenario_id="impossible", buyer=buyer, supplier=supplier, max_rounds=6)
    result = engine.run()
    assert not result.deal_reached
    assert result.outcome == Outcome.NO_DEAL_MAX_ROUNDS
    assert result.final_offer is None


def test_transcript_is_fully_serializable():
    buyer, supplier = make_easy_scenario()
    engine = NegotiationEngine(scenario_id="easy", buyer=buyer, supplier=supplier, max_rounds=12)
    result = engine.run()
    payload = result.to_dict()
    assert payload["scenario_id"] == "easy"
    assert isinstance(payload["transcript"], list)
    assert all("price" in offer for offer in payload["transcript"])
