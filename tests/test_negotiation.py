from reqmorph.agents.rule_policy import PriceOnlyBuyerPolicy, RequirementMutableBuyerPolicy, SupplierRulePolicy
from reqmorph.guardrail import Guardrail
from reqmorph.market import MarketDataFeed
from reqmorph.negotiation import NegotiationEngine
from reqmorph.scenarios import generate_scenarios


def test_price_only_baseline_succeeds_when_budget_is_generous():
    scenario = generate_scenarios(1, seed=0)[0]
    scenario.buyer_max_budget = scenario.envelope.base_cost * 2.0  # plenty of headroom
    feed = MarketDataFeed(scenario.category, seed=1)
    buyer = PriceOnlyBuyerPolicy(max_budget=scenario.buyer_max_budget)
    supplier = SupplierRulePolicy(scenario.envelope)
    engine = NegotiationEngine(buyer, supplier, scenario.envelope, feed)
    outcome = engine.run(scenario.requirement)
    assert outcome.deal_reached
    assert outcome.final_price is not None
    assert outcome.final_price <= scenario.buyer_max_budget


def test_price_only_baseline_fails_when_budget_below_floor():
    scenario = generate_scenarios(1, seed=0)[0]
    scenario.buyer_max_budget = scenario.envelope.base_cost * 0.5  # below any feasible floor
    feed = MarketDataFeed(scenario.category, seed=1)
    buyer = PriceOnlyBuyerPolicy(max_budget=scenario.buyer_max_budget)
    supplier = SupplierRulePolicy(scenario.envelope)
    engine = NegotiationEngine(buyer, supplier, scenario.envelope, feed)
    outcome = engine.run(scenario.requirement)
    assert not outcome.deal_reached
    assert outcome.failure_reason is not None


def test_requirement_mutable_policy_recovers_deal_baseline_cannot():
    scenario = generate_scenarios(1, seed=0)[0]
    scenario.buyer_max_budget = scenario.envelope.base_cost * 0.85  # unaffordable at original spec

    baseline_feed = MarketDataFeed(scenario.category, seed=1)
    baseline_engine = NegotiationEngine(
        PriceOnlyBuyerPolicy(scenario.buyer_max_budget), SupplierRulePolicy(scenario.envelope), scenario.envelope, baseline_feed
    )
    baseline_outcome = baseline_engine.run(scenario.requirement)
    assert not baseline_outcome.deal_reached

    reqmorph_feed = MarketDataFeed(scenario.category, seed=1)
    reqmorph_engine = NegotiationEngine(
        RequirementMutableBuyerPolicy(scenario.buyer_max_budget, guardrail=Guardrail()),
        SupplierRulePolicy(scenario.envelope),
        scenario.envelope,
        reqmorph_feed,
    )
    reqmorph_outcome = reqmorph_engine.run(scenario.requirement)
    assert reqmorph_outcome.deal_reached
    assert len(reqmorph_outcome.mutations_applied) > 0


def test_guardrail_blocks_sensitive_mutation_and_policy_tries_alternatives():
    scenario = generate_scenarios(1, seed=0)[0]
    scenario.buyer_max_budget = scenario.envelope.base_cost * 0.85
    feed = MarketDataFeed(scenario.category, seed=1)
    guardrail = Guardrail()  # fail-closed: material_grade (flagged_sensitive) mutation always denied
    buyer = RequirementMutableBuyerPolicy(scenario.buyer_max_budget, guardrail=guardrail)
    engine = NegotiationEngine(buyer, SupplierRulePolicy(scenario.envelope), scenario.envelope, feed)
    outcome = engine.run(scenario.requirement)
    assert all(m.attribute != "material_grade" for m in outcome.mutations_applied)
