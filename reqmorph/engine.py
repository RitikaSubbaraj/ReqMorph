"""Single-tier negotiation engine: runs the alternating-offers protocol.

Buyer opens; supplier accepts/counters/walks away; buyer accepts/counters/
walks away; repeat until a deal is struck, someone walks away, or
`max_rounds` is exhausted. Every offer -- including the opening one -- is
recorded in the transcript, which is the evidence artifact referenced in
the methodology ("sample negotiation transcripts").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from reqmorph.agents import BuyerAgent, SupplierAgent
from reqmorph.offer import Offer


class Outcome(str, Enum):
    DEAL = "deal"
    NO_DEAL_WALK_AWAY = "no_deal_walk_away"
    NO_DEAL_MAX_ROUNDS = "no_deal_max_rounds"


@dataclass
class NegotiationResult:
    scenario_id: str
    outcome: Outcome
    rounds_used: int
    transcript: list[Offer] = field(default_factory=list)
    final_offer: Offer | None = None
    buyer_mutated_requirement: bool = False

    @property
    def deal_reached(self) -> bool:
        return self.outcome == Outcome.DEAL

    def to_dict(self) -> dict:
        return {
            "scenario_id": self.scenario_id,
            "outcome": self.outcome.value,
            "rounds_used": self.rounds_used,
            "deal_reached": self.deal_reached,
            "buyer_mutated_requirement": self.buyer_mutated_requirement,
            "final_offer": self.final_offer.to_dict() if self.final_offer else None,
            "transcript": [offer.to_dict() for offer in self.transcript],
        }


@dataclass
class NegotiationEngine:
    scenario_id: str
    buyer: BuyerAgent
    supplier: SupplierAgent
    max_rounds: int = 10

    def run(self) -> NegotiationResult:
        transcript: list[Offer] = []

        opening = self.buyer.opening_offer()
        transcript.append(opening)
        current_offer = opening

        round_number = 0
        while round_number < self.max_rounds:
            round_number += 1

            decision, counter = self.supplier.respond(current_offer, round_number, self.max_rounds)
            if decision == "accept":
                return self._finish(Outcome.DEAL, round_number, transcript, current_offer)
            if decision == "walk_away":
                return self._finish(Outcome.NO_DEAL_WALK_AWAY, round_number, transcript, current_offer)
            transcript.append(counter)
            current_offer = counter

            decision, counter = self.buyer.respond(current_offer, round_number, self.max_rounds)
            if decision == "accept":
                return self._finish(Outcome.DEAL, round_number, transcript, current_offer)
            if decision == "walk_away":
                return self._finish(Outcome.NO_DEAL_WALK_AWAY, round_number, transcript, current_offer)
            transcript.append(counter)
            current_offer = counter

        return self._finish(Outcome.NO_DEAL_MAX_ROUNDS, round_number, transcript, current_offer)

    def _finish(
        self, outcome: Outcome, rounds_used: int, transcript: list[Offer], final_offer: Offer
    ) -> NegotiationResult:
        mutated = any(offer.mutated_attributes for offer in transcript if offer.proposer == "buyer")
        return NegotiationResult(
            scenario_id=self.scenario_id,
            outcome=outcome,
            rounds_used=rounds_used,
            transcript=transcript,
            final_offer=final_offer if outcome == Outcome.DEAL else None,
            buyer_mutated_requirement=mutated,
        )
