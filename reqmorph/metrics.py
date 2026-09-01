"""Evaluation metrics: deal-recovery rate, negotiation efficiency, and outcomes.

These operationalize Research Challenge 6 / Objective 6: "no existing
benchmark measures deal recovery via requirement mutation" and "evaluate
... on deal-recovery rate, negotiation efficiency, and cascade propagation
time" (cascade timing is out of scope until multi-tier propagation exists --
see PROGRESS.md).
"""

from __future__ import annotations

from dataclasses import dataclass

from reqmorph.engine import NegotiationResult


@dataclass(frozen=True)
class ScenarioComparison:
    scenario_id: str
    mutable_calm: NegotiationResult
    baseline_calm: NegotiationResult
    mutable_shocked: NegotiationResult
    baseline_shocked: NegotiationResult

    @property
    def deal_recovered_under_shock(self) -> bool:
        """True if requirement mutation closed a deal the fixed-spec baseline lost."""
        return self.mutable_shocked.deal_reached and not self.baseline_shocked.deal_reached

    def to_dict(self) -> dict:
        return {
            "scenario_id": self.scenario_id,
            "deal_recovered_under_shock": self.deal_recovered_under_shock,
            "calm": {
                "mutable": self.mutable_calm.to_dict(),
                "baseline": self.baseline_calm.to_dict(),
            },
            "shocked": {
                "mutable": self.mutable_shocked.to_dict(),
                "baseline": self.baseline_shocked.to_dict(),
            },
        }


def deal_recovery_rate(comparisons: list[ScenarioComparison]) -> float:
    if not comparisons:
        return 0.0
    return sum(c.deal_recovered_under_shock for c in comparisons) / len(comparisons)


def mean_rounds_to_deal(results: list[NegotiationResult]) -> float | None:
    deals = [r.rounds_used for r in results if r.deal_reached]
    if not deals:
        return None
    return sum(deals) / len(deals)


def deal_rate(results: list[NegotiationResult]) -> float:
    if not results:
        return 0.0
    return sum(r.deal_reached for r in results) / len(results)


def summarize(comparisons: list[ScenarioComparison]) -> dict:
    mutable_shocked = [c.mutable_shocked for c in comparisons]
    baseline_shocked = [c.baseline_shocked for c in comparisons]
    mutable_calm = [c.mutable_calm for c in comparisons]
    baseline_calm = [c.baseline_calm for c in comparisons]
    return {
        "n_scenarios": len(comparisons),
        "deal_recovery_rate": deal_recovery_rate(comparisons),
        "calm_market": {
            "mutable_deal_rate": deal_rate(mutable_calm),
            "baseline_deal_rate": deal_rate(baseline_calm),
            "mutable_mean_rounds": mean_rounds_to_deal(mutable_calm),
            "baseline_mean_rounds": mean_rounds_to_deal(baseline_calm),
        },
        "shocked_market": {
            "mutable_deal_rate": deal_rate(mutable_shocked),
            "baseline_deal_rate": deal_rate(baseline_shocked),
            "mutable_mean_rounds": mean_rounds_to_deal(mutable_shocked),
            "baseline_mean_rounds": mean_rounds_to_deal(baseline_shocked),
        },
    }
