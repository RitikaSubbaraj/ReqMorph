#!/usr/bin/env python3
"""CLI: run the requirement-mutable vs. price-only baseline comparison and save results.

Usage:
    python scripts/run_experiment.py --n 30 --seed 0 --out results/run1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reqmorph.evaluate import run_evaluation  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=30, help="number of scenarios")
    parser.add_argument("--seed", type=int, default=0, help="scenario generation seed")
    parser.add_argument("--max-rounds", type=int, default=12, help="max negotiation rounds per run")
    parser.add_argument("--out", type=str, default=None, help="optional path to write a JSON report")
    args = parser.parse_args()

    report = run_evaluation(n_scenarios=args.n, seed=args.seed, max_rounds=args.max_rounds)
    print(report.summary())

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_scenarios": report.n_scenarios,
            "baseline_deal_rate": report.baseline_deal_rate,
            "reqmorph_deal_rate": report.reqmorph_deal_rate,
            "deal_recovery_rate": report.deal_recovery_rate,
            "avg_rounds_baseline": report.avg_rounds_baseline,
            "avg_rounds_reqmorph": report.avg_rounds_reqmorph,
            "scenarios": [
                {
                    "scenario_id": r.scenario_id,
                    "category": r.category,
                    "buyer_max_budget": r.buyer_max_budget,
                    "baseline_deal_reached": r.baseline.deal_reached,
                    "baseline_final_price": r.baseline.final_price,
                    "baseline_rounds": r.baseline.rounds,
                    "baseline_failure_reason": r.baseline.failure_reason,
                    "reqmorph_deal_reached": r.reqmorph.deal_reached,
                    "reqmorph_final_price": r.reqmorph.final_price,
                    "reqmorph_rounds": r.reqmorph.rounds,
                    "reqmorph_mutations_applied": [
                        {"attribute": m.attribute, "old_value": m.old_value, "new_value": m.new_value}
                        for m in r.reqmorph.mutations_applied
                    ],
                    "reqmorph_failure_reason": r.reqmorph.failure_reason,
                }
                for r in report.results
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"\nWrote detailed report to {out_path}")


if __name__ == "__main__":
    main()
