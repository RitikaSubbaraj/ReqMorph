"""LLM-backed buyer policy: an Anthropic model reasons over the same context
``RequirementMutableBuyerPolicy`` uses, but chooses its own action via
structured tool-calling instead of the fixed coordinate-search heuristic.

Requires ``ANTHROPIC_API_KEY`` in the environment. When it isn't set (e.g.
running the evaluation harness/tests in this sandbox), callers should fall
back to ``RequirementMutableBuyerPolicy`` — see ``reqmorph.agents.factory``.
This module is exercised by ``tests/test_llm_policy.py`` only when a key is
present; it is otherwise skipped, not stubbed out.
"""

from __future__ import annotations

import json
import os

from reqmorph.agents.base import BuyerPolicy, NegotiationState, Offer, WalkAway
from reqmorph.guardrail import Guardrail
from reqmorph.market import MarketState
from reqmorph.schema import RequirementMutationError, RequirementSchema

_RESPOND_TOOL = {
    "name": "respond_to_offer",
    "description": "Decide how the buyer agent responds to the supplier's latest offer.",
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["accept", "mutate_requirement", "walk_away"],
                "description": (
                    "accept: take the supplier's offer as-is. "
                    "mutate_requirement: propose changing one mutable attribute to a new value, "
                    "to try to bring the supplier's cost within budget. "
                    "walk_away: no further negotiation can succeed."
                ),
            },
            "attribute": {"type": "string", "description": "Attribute name to mutate (only for mutate_requirement)."},
            "new_value": {
                "description": "New value for that attribute (only for mutate_requirement).",
            },
            "rationale": {"type": "string", "description": "One sentence explaining the decision."},
        },
        "required": ["action", "rationale"],
    },
}


def is_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


class LLMBuyerPolicy(BuyerPolicy):
    """Buyer policy whose accept/mutate/walk-away decisions come from a Claude model call."""

    def __init__(
        self,
        max_budget: float,
        guardrail: Guardrail | None = None,
        model: str = "claude-sonnet-5",
    ) -> None:
        if not is_available():
            raise RuntimeError("ANTHROPIC_API_KEY is not set; LLMBuyerPolicy is unavailable")
        import anthropic

        self.max_budget = max_budget
        self.guardrail = guardrail or Guardrail()
        self.model = model
        self._client = anthropic.Anthropic()
        self._tried: set[tuple[str, str]] = set()

    def open(self, requirement: RequirementSchema, market_state: MarketState) -> Offer:
        return Offer(
            round_num=0,
            proposer="buyer",
            requirement=requirement,
            price=round(self.max_budget * 0.85, 2),
            lead_time_days=0.0,
            rationale="opening offer at 85% of budget, original spec",
        )

    def _build_prompt(self, state: NegotiationState, supplier_offer: Offer) -> str:
        req = supplier_offer.requirement
        mutable = {
            name: {
                "value": attr.value,
                "bound": {
                    "min": attr.bound.min_value if attr.bound else None,
                    "max": attr.bound.max_value if attr.bound else None,
                    "allowed_values": sorted(attr.bound.allowed_values) if attr.bound and attr.bound.allowed_values else None,
                },
                "flagged_sensitive": attr.flagged_sensitive,
            }
            for name, attr in req.attributes.items()
            if not attr.locked
        }
        context = {
            "buyer_max_budget": self.max_budget,
            "supplier_offer_price": supplier_offer.price,
            "supplier_offer_lead_time_days": supplier_offer.lead_time_days,
            "supplier_rationale": supplier_offer.rationale,
            "mutable_attributes": mutable,
            "market_cost_index": state.market_state.cost_index,
            "market_source": state.market_state.source,
            "already_tried": sorted(self._tried),
        }
        return (
            "You are a buyer-side procurement negotiation agent. The supplier's offer exceeds "
            "your budget. Decide whether to accept, propose a bounded mutation to one mutable "
            "requirement attribute to try to lower the supplier's cost, or walk away if no "
            "attribute can plausibly help or all have been tried.\n\n"
            f"Context:\n{json.dumps(context, indent=2)}"
        )

    def respond(self, state: NegotiationState, supplier_offer: Offer) -> Offer | None:
        if supplier_offer.price <= self.max_budget:
            return None

        prompt = self._build_prompt(state, supplier_offer)
        message = self._client.messages.create(
            model=self.model,
            max_tokens=512,
            tools=[_RESPOND_TOOL],
            tool_choice={"type": "tool", "name": "respond_to_offer"},
            messages=[{"role": "user", "content": prompt}],
        )
        tool_use = next(b for b in message.content if b.type == "tool_use")
        decision = tool_use.input

        if decision["action"] == "accept":
            return None
        if decision["action"] == "walk_away":
            raise WalkAway(decision.get("rationale", "LLM buyer policy elected to walk away"))

        attr_name = decision["attribute"]
        new_value = decision["new_value"]
        self._tried.add((attr_name, str(new_value)))
        try:
            proposal = supplier_offer.requirement.propose_mutation(attr_name, new_value)
        except RequirementMutationError as exc:
            raise WalkAway(f"LLM proposed an invalid mutation ({exc}); treating as no viable path") from exc

        gate = self.guardrail.review(proposal)
        if not gate.allowed:
            state.mutations_blocked.append(proposal)
            raise WalkAway(f"guardrail blocked mutation of flagged attribute '{attr_name}'")

        mutated_requirement = supplier_offer.requirement.apply_mutation(proposal)
        state.mutations_applied.append(proposal)
        return Offer(
            round_num=state.round_num,
            proposer="buyer",
            requirement=mutated_requirement,
            price=round(self.max_budget * 0.85, 2),
            lead_time_days=supplier_offer.lead_time_days,
            rationale=decision.get("rationale", f"LLM proposed mutating '{attr_name}' to {new_value!r}"),
        )
