"""The unit of exchange between agents during a negotiation round."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping

Proposer = Literal["buyer", "supplier"]


@dataclass(frozen=True)
class Offer:
    """A single proposal on the table: a requirement snapshot plus terms.

    Bundling the requirement snapshot into the offer (rather than only
    price/quantity/lead-time, as in price-only negotiation protocols) is
    what makes the requirement itself part of the negotiated object.
    """

    round_number: int
    proposer: Proposer
    requirement_snapshot: Mapping[str, object]
    price: float
    quantity: int
    lead_time_days: float
    rationale: str = ""
    mutated_attributes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "round_number": self.round_number,
            "proposer": self.proposer,
            "requirement_snapshot": dict(self.requirement_snapshot),
            "price": self.price,
            "quantity": self.quantity,
            "lead_time_days": self.lead_time_days,
            "rationale": self.rationale,
            "mutated_attributes": list(self.mutated_attributes),
        }
