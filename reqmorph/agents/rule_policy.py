"""Deterministic rule-based negotiation policies.

These serve two purposes:

1. ``SupplierRulePolicy`` and ``PriceOnlyBuyerPolicy`` together reproduce
   the price-only negotiation protocol common across the reviewed
   literature (AgenticPay 2026, Xia et al. 2024, Kirshner et al. 2026): the
   requirement is fixed, and negotiation moves only along price.
2. ``RequirementMutableBuyerPolicy`` is the rule-based reference
   implementation of ReqMorph's core idea (Objective 1): when the fixed
   requirement is unaffordable, the buyer searches for a bounded requirement
   mutation that brings the supplier's cost floor within budget, subject to
   the guardrail (Objective 5).

Both buyer policies are deliberately swappable with an LLM-backed policy
(``reqmorph.agents.llm_policy``) that makes the same accept/counter/mutate
decisions via an Anthropic model instead of this fixed heuristic — the
negotiation engine and evaluation harness treat them identically.
"""

from __future__ import annotations

from reqmorph.agents.base import BuyerPolicy, NegotiationState, Offer, SupplierPolicy, WalkAway
from reqmorph.capability import CapabilityEnvelope
from reqmorph.guardrail import Guardrail
from reqmorph.market import MarketState
from reqmorph.schema import RequirementMutationError, RequirementSchema

SURPLUS_SPLIT = 0.5  # deal settles halfway between supplier's floor and buyer's budget


class SupplierRulePolicy(SupplierPolicy):
    """Quotes via the capability envelope; never accepts below cost*(1+min_margin)."""

    def __init__(self, envelope: CapabilityEnvelope, min_margin: float = 0.08) -> None:
        self.envelope = envelope
        self.min_margin = min_margin

    def floor_price(self, requirement: RequirementSchema) -> tuple[bool, float, float, list[str]]:
        quote = self.envelope.quote(requirement)
        floor = quote.cost * (1 + self.min_margin)
        return quote.feasible, floor, quote.lead_time_days, quote.violated_attributes

    def respond(self, state: NegotiationState, buyer_offer: Offer) -> Offer | None:
        feasible, floor, lead_time, violated = self.floor_price(buyer_offer.requirement)
        if not feasible:
            raise WalkAway(f"requirement outside this supplier's capability envelope: {violated}")
        if buyer_offer.price >= floor:
            return None  # accept
        return Offer(
            round_num=state.round_num,
            proposer="supplier",
            requirement=buyer_offer.requirement,
            price=round(floor, 2),
            lead_time_days=lead_time,
            rationale=(
                f"cost-plus-margin floor ${floor:.2f} at market cost index "
                f"{state.market_state.cost_index:.3f} ({state.market_state.source})"
            ),
        )


class PriceOnlyBuyerPolicy(BuyerPolicy):
    """Baseline: negotiates price only, never touches the requirement."""

    def __init__(self, max_budget: float) -> None:
        self.max_budget = max_budget

    def open(self, requirement: RequirementSchema, market_state: MarketState) -> Offer:
        return Offer(
            round_num=0,
            proposer="buyer",
            requirement=requirement,
            price=round(self.max_budget * 0.85, 2),
            lead_time_days=0.0,
            rationale="opening offer at 85% of budget, fixed spec",
        )

    def respond(self, state: NegotiationState, supplier_offer: Offer) -> Offer | None:
        if supplier_offer.price <= self.max_budget:
            return None  # accept: within budget
        raise WalkAway(
            f"supplier floor ${supplier_offer.price:.2f} exceeds budget ${self.max_budget:.2f}; "
            "requirement is fixed so no further concession is possible"
        )


class RequirementMutableBuyerPolicy(BuyerPolicy):
    """ReqMorph reference policy: searches bounded requirement mutations to recover a deal."""

    def __init__(self, max_budget: float, guardrail: Guardrail | None = None) -> None:
        self.max_budget = max_budget
        self.guardrail = guardrail or Guardrail()
        self._candidates: list[tuple[str, object]] | None = None
        self._best_requirement: RequirementSchema | None = None
        self._best_price: float | None = None

    def open(self, requirement: RequirementSchema, market_state: MarketState) -> Offer:
        self._best_requirement = requirement
        return Offer(
            round_num=0,
            proposer="buyer",
            requirement=requirement,
            price=round(self.max_budget * 0.85, 2),
            lead_time_days=0.0,
            rationale="opening offer at 85% of budget, original spec",
        )

    def _build_candidates(self, requirement: RequirementSchema) -> list[tuple[str, object]]:
        candidates: list[tuple[str, object]] = []
        for name in requirement.mutable_attributes():
            attr = requirement.attributes[name]
            bound = attr.bound
            assert bound is not None
            if bound.allowed_values is not None:
                for value in sorted(bound.allowed_values):
                    if value != attr.value:
                        candidates.append((name, value))
            else:
                for value in (bound.max_value, bound.min_value):
                    if value is not None and value != attr.value:
                        candidates.append((name, value))
        return candidates

    def respond(self, state: NegotiationState, supplier_offer: Offer) -> Offer | None:
        if supplier_offer.price <= self.max_budget:
            self._best_requirement = supplier_offer.requirement
            self._best_price = supplier_offer.price
            return None  # accept

        current_requirement = supplier_offer.requirement
        if self._candidates is None:
            self._candidates = self._build_candidates(current_requirement)

        best_price = self._best_price if self._best_price is not None else supplier_offer.price

        while self._candidates:
            attr_name, new_value = self._candidates.pop(0)
            try:
                proposal = current_requirement.propose_mutation(attr_name, new_value)
            except RequirementMutationError:
                continue
            decision = self.guardrail.review(proposal)
            if not decision.allowed:
                state.mutations_blocked.append(proposal)
                continue
            mutated_requirement = current_requirement.apply_mutation(proposal)
            state.mutations_applied.append(proposal)
            return Offer(
                round_num=state.round_num,
                proposer="buyer",
                requirement=mutated_requirement,
                price=round(self.max_budget * 0.85, 2),
                lead_time_days=supplier_offer.lead_time_days,
                rationale=f"relaxing '{attr_name}' from {proposal.old_value!r} to {new_value!r} to recover deal within budget",
            )

        raise WalkAway(
            f"exhausted all bounded requirement mutations; best floor ${best_price:.2f} "
            f"still exceeds budget ${self.max_budget:.2f}"
        )
