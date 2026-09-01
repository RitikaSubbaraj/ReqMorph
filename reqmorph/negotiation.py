"""Negotiation engine: runs a buyer policy against a supplier policy, round by round.

Each round advances the real market-data feed one tick and re-applies it to
the supplier's capability envelope before the supplier quotes, so the
zone of agreement can shift mid-negotiation as market conditions move
(Objective 4). The engine itself is policy-agnostic — it works identically
for the rule-based policies in ``reqmorph.agents.rule_policy`` and the
LLM-backed ones in ``reqmorph.agents.llm_policy``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from reqmorph.agents.base import BuyerPolicy, NegotiationState, Offer, SupplierPolicy, WalkAway
from reqmorph.capability import CapabilityEnvelope
from reqmorph.market import MarketDataFeed
from reqmorph.schema import MutationProposal, RequirementSchema


@dataclass
class NegotiationOutcome:
    deal_reached: bool
    rounds: int
    final_price: float | None
    final_requirement: RequirementSchema
    transcript: list[str]
    mutations_applied: list[MutationProposal]
    mutations_blocked: list[MutationProposal]
    failure_reason: str | None = None


@dataclass
class NegotiationEngine:
    buyer: BuyerPolicy
    supplier: SupplierPolicy
    envelope: CapabilityEnvelope
    market_feed: MarketDataFeed
    max_rounds: int = 12

    def run(self, requirement: RequirementSchema) -> NegotiationOutcome:
        transcript: list[str] = []
        state = NegotiationState(round_num=0, market_state=self.market_feed.current())

        buyer_offer = self.buyer.open(requirement, state.market_state)
        transcript.append(self._log(buyer_offer))

        offer = buyer_offer
        for round_num in range(1, self.max_rounds + 1):
            state.round_num = round_num
            state.market_state = self.market_feed.step()
            self.envelope.apply_market_state(
                state.market_state.cost_multiplier, state.market_state.lead_time_multiplier
            )

            responder = self.supplier if offer.proposer == "buyer" else self.buyer
            try:
                reply = responder.respond(state, offer)
            except WalkAway as exc:
                return NegotiationOutcome(
                    deal_reached=False,
                    rounds=round_num,
                    final_price=None,
                    final_requirement=offer.requirement,
                    transcript=transcript,
                    mutations_applied=state.mutations_applied,
                    mutations_blocked=state.mutations_blocked,
                    failure_reason=str(exc),
                )

            if reply is None:
                return NegotiationOutcome(
                    deal_reached=True,
                    rounds=round_num,
                    final_price=offer.price,
                    final_requirement=offer.requirement,
                    transcript=transcript,
                    mutations_applied=state.mutations_applied,
                    mutations_blocked=state.mutations_blocked,
                )

            reply.round_num = round_num
            transcript.append(self._log(reply))
            state.history.append(offer)
            offer = reply

        return NegotiationOutcome(
            deal_reached=False,
            rounds=self.max_rounds,
            final_price=None,
            final_requirement=offer.requirement,
            transcript=transcript,
            mutations_applied=state.mutations_applied,
            mutations_blocked=state.mutations_blocked,
            failure_reason=f"round limit ({self.max_rounds}) reached without convergence",
        )

    @staticmethod
    def _log(offer: Offer) -> str:
        return (
            f"[round {offer.round_num}] {offer.proposer}: price=${offer.price:.2f} "
            f"lead_time={offer.lead_time_days:.1f}d :: {offer.rationale}"
        )
