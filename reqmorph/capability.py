"""Supplier capability envelopes: ranges of deliverable specs, not single quotes.

This is the Objective 2 artifact: instead of a supplier agent exposing one
(spec, price, lead-time) quote, it exposes an `AttributeCapability` range per
negotiable attribute plus a pricing/lead-time model over that range, so a
buyer's spec mutation proposal can be *priced* rather than simply accepted
or rejected outright.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

Numeric = float


@dataclass(frozen=True)
class AttributeCapability:
    """What a supplier can feasibly deliver for one attribute, and at what cost.

    `preferred_value` is the value the supplier can produce most cheaply
    (typically its standard process point). Moving away from it toward
    `min_value`/`max_value` costs `cost_slope` fraction of base price per
    unit of deviation, and adds `lead_time_slope` days per unit of deviation.
    """

    name: str
    min_value: Numeric
    max_value: Numeric
    preferred_value: Numeric
    cost_slope: float = 0.0
    lead_time_slope: float = 0.0

    def is_feasible(self, value: Numeric) -> bool:
        return self.min_value <= value <= self.max_value

    def deviation(self, value: Numeric) -> float:
        return abs(value - self.preferred_value)

    def extra_cost_fraction(self, value: Numeric) -> float:
        return self.cost_slope * self.deviation(value)

    def extra_lead_time_days(self, value: Numeric) -> float:
        return self.lead_time_slope * self.deviation(value)


class InfeasibleRequirementError(Exception):
    """Raised when a requested spec falls outside every capability range."""


@dataclass(frozen=True)
class SupplierCapabilityEnvelope:
    """A supplier's full capability surface for one requirement category."""

    supplier_id: str
    base_price: float
    base_lead_time_days: float
    min_price: float  # BATNA / walk-away floor -- never quote below this
    max_lead_time_days: float
    attribute_capabilities: Mapping[str, AttributeCapability] = field(default_factory=dict)

    def is_feasible(self, requirement_snapshot: Mapping[str, object]) -> bool:
        for name, cap in self.attribute_capabilities.items():
            if name not in requirement_snapshot:
                continue
            value = requirement_snapshot[name]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if not cap.is_feasible(value):
                    return False
        return True

    def quote_for(self, requirement_snapshot: Mapping[str, object]) -> tuple[float, float]:
        """Return `(unit_price, lead_time_days)` for the given spec snapshot.

        Price is per unit throughout this codebase -- quantity is carried on
        the `Offer` for informational/cascade purposes but does not scale
        the quoted price, so buyer and supplier reason about the same price
        scale regardless of order size.

        Raises `InfeasibleRequirementError` if any attribute falls outside
        this supplier's capability range -- i.e. no mutation, however
        generous, would let this supplier deliver it.
        """
        if not self.is_feasible(requirement_snapshot):
            raise InfeasibleRequirementError(
                f"supplier '{self.supplier_id}' cannot deliver requested spec"
            )
        price = self.base_price
        lead_time = self.base_lead_time_days
        for name, cap in self.attribute_capabilities.items():
            if name not in requirement_snapshot:
                continue
            value = requirement_snapshot[name]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                price += self.base_price * cap.extra_cost_fraction(value)
                lead_time += cap.extra_lead_time_days(value)
        price = max(price, self.min_price)
        lead_time = min(lead_time, self.max_lead_time_days)
        return price, lead_time

    def best_feasible_mutation(
        self, attribute_name: str, buyer_direction: float
    ) -> Numeric | None:
        """Cheapest value this supplier could deliver for `attribute_name`.

        `buyer_direction` is +1 if the buyer is trying to relax the spec
        upward, -1 if downward; used only to pick between two equally cheap
        boundary values when `preferred_value` is out of the buyer's range.
        Returns `None` if the attribute has no declared capability (i.e. the
        supplier treats it as a pass-through, always feasible).
        """
        cap = self.attribute_capabilities.get(attribute_name)
        if cap is None:
            return None
        return cap.preferred_value
