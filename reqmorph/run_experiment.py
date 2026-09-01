"""CLI: run all sample scenarios (mutable vs. baseline agents, calm vs. shocked
market) and write transcripts + a metrics summary to `results/`.

Usage:
    python -m reqmorph.run_experiment [--output-dir results] [--max-rounds 12]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from reqmorph.agents import BuyerAgent, SupplierAgent
from reqmorph.engine import NegotiationEngine
from reqmorph.metrics import ScenarioComparison, summarize
from reqmorph.scenarios import Scenario, all_scenarios


def run_scenario(scenario: Scenario, max_rounds: int) -> ScenarioComparison:
    def run(variant: str, market: str):
        params = scenario.mutable_buyer_params if variant == "mutable" else scenario.baseline_buyer_params
        capability = scenario.calm_capability if market == "calm" else scenario.shocked_capability
        buyer = BuyerAgent(
            agent_id=f"{scenario.scenario_id}-buyer-{variant}",
            requirement=scenario.requirement,
            params=params,
            approval_gate=scenario.approval_gate,
        )
        supplier = SupplierAgent(
            agent_id=f"{scenario.scenario_id}-supplier-{market}",
            capability=capability,
        )
        engine = NegotiationEngine(
            scenario_id=f"{scenario.scenario_id}-{variant}-{market}",
            buyer=buyer,
            supplier=supplier,
            max_rounds=max_rounds,
        )
        return engine.run()

    return ScenarioComparison(
        scenario_id=scenario.scenario_id,
        mutable_calm=run("mutable", "calm"),
        baseline_calm=run("baseline", "calm"),
        mutable_shocked=run("mutable", "shocked"),
        baseline_shocked=run("baseline", "shocked"),
    )


def _print_table(comparisons: list[ScenarioComparison]) -> None:
    header = f"{'scenario':<24} {'market':<9} {'variant':<9} {'outcome':<20} {'rounds':>6} {'final price':>12}"
    print(header)
    print("-" * len(header))
    for c in comparisons:
        for market, mutable, baseline in (
            ("calm", c.mutable_calm, c.baseline_calm),
            ("shocked", c.mutable_shocked, c.baseline_shocked),
        ):
            for variant, result in (("mutable", mutable), ("baseline", baseline)):
                price = f"{result.final_offer.price:.2f}" if result.final_offer else "-"
                print(
                    f"{c.scenario_id:<24} {market:<9} {variant:<9} {result.outcome.value:<20} "
                    f"{result.rounds_used:>6} {price:>12}"
                )
        recovered = "YES" if c.deal_recovered_under_shock else "no"
        print(f"  -> deal recovered via requirement mutation under shock: {recovered}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-rounds", type=int, default=12)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparisons = [run_scenario(s, args.max_rounds) for s in all_scenarios()]

    _print_table(comparisons)
    summary = summarize(comparisons)
    print("Summary:")
    print(json.dumps(summary, indent=2))

    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for c in comparisons:
        (args.output_dir / f"{c.scenario_id}.json").write_text(json.dumps(c.to_dict(), indent=2))
    print(f"\nWrote summary + per-scenario transcripts to {args.output_dir}/")


if __name__ == "__main__":
    main()
