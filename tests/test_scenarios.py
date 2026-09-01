from reqmorph.metrics import deal_recovery_rate, summarize
from reqmorph.run_experiment import run_scenario
from reqmorph.scenarios import all_scenarios


def test_all_scenarios_build_without_error():
    scenarios = all_scenarios()
    assert len(scenarios) == 3
    ids = {s.scenario_id for s in scenarios}
    assert ids == {"electronics_subassembly", "packaging", "specialty_material"}


def test_calm_market_reaches_deal_for_both_variants():
    for scenario in all_scenarios():
        comparison = run_scenario(scenario, max_rounds=14)
        assert comparison.mutable_calm.deal_reached, scenario.scenario_id
        assert comparison.baseline_calm.deal_reached, scenario.scenario_id


def test_requirement_mutation_recovers_deals_the_fixed_spec_baseline_loses():
    comparisons = [run_scenario(s, max_rounds=14) for s in all_scenarios()]
    # Baseline (fixed spec) must never do *better* than the mutable buyer under shock.
    for c in comparisons:
        if c.baseline_shocked.deal_reached:
            assert c.mutable_shocked.deal_reached
    rate = deal_recovery_rate(comparisons)
    assert rate > 0.0, "expected at least one scenario to demonstrate deal recovery via mutation"


def test_mutable_agent_is_at_least_as_efficient_as_baseline_in_calm_market():
    comparisons = [run_scenario(s, max_rounds=14) for s in all_scenarios()]
    summary = summarize(comparisons)
    assert summary["calm_market"]["mutable_mean_rounds"] <= summary["calm_market"]["baseline_mean_rounds"]


def test_baseline_never_mutates_the_requirement():
    for scenario in all_scenarios():
        comparison = run_scenario(scenario, max_rounds=14)
        for result in (comparison.baseline_calm, comparison.baseline_shocked):
            assert not result.buyer_mutated_requirement
