"""Evaluation harness: requirement-mutable agents vs. a price-only baseline.

Implements Research Objective 6. For each generated scenario, runs the same
requirement, capability envelope, and real market-data path through two
buyer policies — ``PriceOnlyBuyerPolicy`` (reproducing the fixed-spec
protocol common in the reviewed literature) and
``RequirementMutableBuyerPolicy`` (ReqMorph) — against the same
``SupplierRulePolicy``, then reports:

  * deal-recovery rate: fraction of scenarios where the baseline fails to
    reach a deal but ReqMorph does, by mutating the requirement
  * overall deal rate for each policy
  * average rounds-to-convergence for each policy, on scenarios where it
    reached a deal (an efficiency metric, comparable to the negotiation
    literature's convergence-round benchmarks, e.g. AgenticPay 2026)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

from reqmorph.agents.rule_policy import PriceOnlyBuyerPolicy, RequirementMutableBuyerPolicy, SupplierRulePolicy
from reqmorph.guardrail import Guardrail
from reqmorph.market import MarketDataFeed
from reqmorph.negotiation import NegotiationEngine, NegotiationOutcome
from reqmorph.scenarios import Scenario, generate_scenarios


@dataclass
class ScenarioResult:
    scenario_id: str
    category: str
    buyer_max_budget: float
    baseline: NegotiationOutcome
    reqmorph: NegotiationOutcome


@dataclass
class EvaluationReport:
    n_scenarios: int
    results: list[ScenarioResult] = field(default_factory=list)

    @property
    def baseline_deal_rate(self) -> float:
        return _rate(r.baseline.deal_reached for r in self.results)

    @property
    def reqmorph_deal_rate(self) -> float:
        return _rate(r.reqmorph.deal_reached for r in self.results)

    @property
    def deal_recovery_rate(self) -> float:
        """Fraction of ALL scenarios recovered by ReqMorph after the baseline failed."""
        recovered = sum(1 for r in self.results if not r.baseline.deal_reached and r.reqmorph.deal_reached)
        return recovered / self.n_scenarios if self.n_scenarios else 0.0

    @property
    def avg_rounds_baseline(self) -> float:
        return _avg(r.baseline.rounds for r in self.results if r.baseline.deal_reached)

    @property
    def avg_rounds_reqmorph(self) -> float:
        return _avg(r.reqmorph.rounds for r in self.results if r.reqmorph.deal_reached)

    def summary(self) -> str:
        lines = [
            f"Scenarios evaluated: {self.n_scenarios}",
            f"Baseline (price-only) deal rate:   {self.baseline_deal_rate:.1%}",
            f"ReqMorph deal rate:                {self.reqmorph_deal_rate:.1%}",
            f"Deal-recovery rate (ReqMorph over baseline failures): {self.deal_recovery_rate:.1%}",
            f"Avg rounds to converge, baseline:   {self.avg_rounds_baseline:.2f}",
            f"Avg rounds to converge, ReqMorph:   {self.avg_rounds_reqmorph:.2f}",
        ]
        return "\n".join(lines)


def _rate(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _avg(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _market_seed(scenario: Scenario) -> int:
    return abs(hash(scenario.scenario_id)) % (2**31)


def _run_baseline(scenario: Scenario, max_rounds: int) -> NegotiationOutcome:
    envelope = copy.deepcopy(scenario.envelope)
    requirement = copy.deepcopy(scenario.requirement)
    feed = MarketDataFeed(scenario.category, seed=_market_seed(scenario))
    buyer = PriceOnlyBuyerPolicy(max_budget=scenario.buyer_max_budget)
    supplier = SupplierRulePolicy(envelope)
    engine = NegotiationEngine(buyer=buyer, supplier=supplier, envelope=envelope, market_feed=feed, max_rounds=max_rounds)
    return engine.run(requirement)


def _run_reqmorph(scenario: Scenario, max_rounds: int) -> NegotiationOutcome:
    envelope = copy.deepcopy(scenario.envelope)
    requirement = copy.deepcopy(scenario.requirement)
    feed = MarketDataFeed(scenario.category, seed=_market_seed(scenario))
    buyer = RequirementMutableBuyerPolicy(max_budget=scenario.buyer_max_budget, guardrail=Guardrail())
    supplier = SupplierRulePolicy(envelope)
    engine = NegotiationEngine(buyer=buyer, supplier=supplier, envelope=envelope, market_feed=feed, max_rounds=max_rounds)
    return engine.run(requirement)


def run_evaluation(n_scenarios: int = 30, seed: int = 0, max_rounds: int = 12) -> EvaluationReport:
    scenarios = generate_scenarios(n_scenarios, seed=seed)
    report = EvaluationReport(n_scenarios=n_scenarios)
    for scenario in scenarios:
        baseline_outcome = _run_baseline(scenario, max_rounds)
        reqmorph_outcome = _run_reqmorph(scenario, max_rounds)
        report.results.append(
            ScenarioResult(
                scenario_id=scenario.scenario_id,
                category=scenario.category,
                buyer_max_budget=scenario.buyer_max_budget,
                baseline=baseline_outcome,
                reqmorph=reqmorph_outcome,
            )
        )
    return report
