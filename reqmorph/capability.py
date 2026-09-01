"""Supplier capability envelope: a range of deliverable specs, not a single quote.

Implements Research Objective 2. Instead of a supplier agent returning one
(spec, price, lead-time) point, it exposes a structured envelope the buyer
agent (or an LLM policy) can reason over: for any requirement variant within
the envelope, ``quote()`` derives the cost and lead time that variant would
cost this supplier, given current market conditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from reqmorph.schema import RequirementSchema


@dataclass
class Quote:
    feasible: bool
    cost: float
    lead_time_days: float
    violated_attributes: list[str] = field(default_factory=list)


@dataclass
class CapabilityEnvelope:
    """A supplier's deliverable range for one procurement category.

    ``spec_ranges`` bounds the numeric attributes this supplier can produce
    at all (independent of the buyer's current requirement). ``cost_sensitivity``
    and ``lead_time_sensitivity`` give the marginal cost/lead-time impact of
    moving an attribute away from its easiest ("nominal") value, so a quote
    can be derived for *any* requirement variant within range rather than
    just the one originally quoted.
    """

    supplier_id: str
    tier: int  # 1 = direct supplier to buyer, 2 = supplies tier-1, etc.
    category: str
    spec_ranges: dict[str, tuple[float, float]]
    nominal_spec: dict[str, float]
    categorical_options: dict[str, frozenset[str]]
    base_cost: float
    cost_sensitivity: dict[str, float]  # $ per unit deviation from nominal_spec
    base_lead_time_days: float
    lead_time_sensitivity: dict[str, float]  # days per unit deviation from nominal_spec
    categorical_cost_delta: dict[str, dict[str, float]] = field(default_factory=dict)
    market_cost_multiplier: float = 1.0
    market_lead_time_multiplier: float = 1.0

    def quote(self, requirement: RequirementSchema) -> Quote:
        cost = self.base_cost
        lead_time = self.base_lead_time_days
        violated: list[str] = []

        for name, (lo, hi) in self.spec_ranges.items():
            if name not in requirement.attributes:
                continue
            value = requirement.get(name)
            if not isinstance(value, (int, float)):
                continue
            if value < lo or value > hi:
                violated.append(name)
                continue
            deviation = value - self.nominal_spec.get(name, value)
            cost += self.cost_sensitivity.get(name, 0.0) * deviation
            lead_time += self.lead_time_sensitivity.get(name, 0.0) * deviation

        for name, allowed in self.categorical_options.items():
            if name not in requirement.attributes:
                continue
            value = requirement.get(name)
            if value not in allowed:
                violated.append(name)
                continue
            cost += self.categorical_cost_delta.get(name, {}).get(value, 0.0)

        cost *= self.market_cost_multiplier
        lead_time *= self.market_lead_time_multiplier

        return Quote(
            feasible=not violated,
            cost=round(cost, 2),
            lead_time_days=round(lead_time, 2),
            violated_attributes=violated,
        )

    def apply_market_state(self, cost_multiplier: float, lead_time_multiplier: float) -> None:
        """Update this envelope in place as live market signals move (Objective 4)."""
        self.market_cost_multiplier = cost_multiplier
        self.market_lead_time_multiplier = lead_time_multiplier
