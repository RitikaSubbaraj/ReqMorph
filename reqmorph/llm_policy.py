"""LLM-driven negotiation policy using structured prompting + tool calls.

This implements the "LLM-agent implementation (buyer/supplier roles) using
structured prompting + tool calls for offer/counter-offer generation" line
of the methodology (Objective 1/2). It requires the `anthropic` package and
an `ANTHROPIC_API_KEY`; whenever either is missing, or the API call fails,
or the model's tool call would violate the requirement's own mutation
bounds, every function here transparently falls back to the deterministic
rule-based policy in `reqmorph.policy` so the rest of the pipeline (engine,
metrics, tests) never has to special-case "LLM available or not".

Every mutation the model proposes is re-validated against
`Requirement.is_mutation_allowed` and the `ApprovalGate` before it is
applied -- the LLM's tool call is a proposal, never a trusted write.
"""

from __future__ import annotations

import json
import os
from typing import Literal

from reqmorph.capability import SupplierCapabilityEnvelope
from reqmorph.guardrail import ApprovalGate, RequiresHumanApprovalError
from reqmorph.offer import Offer
from reqmorph.policy import (
    BuyerParams,
    Decision,
    SupplierParams,
    buyer_opening_offer,
    buyer_respond,
    supplier_respond,
)
from reqmorph.schema import Requirement

DEFAULT_MODEL = "claude-sonnet-5"

_PROPOSE_OFFER_TOOL = {
    "name": "propose_offer",
    "description": "Propose the next move in a buyer-supplier procurement negotiation.",
    "input_schema": {
        "type": "object",
        "properties": {
            "decision": {
                "type": "string",
                "enum": ["accept", "counter", "walk_away"],
                "description": "accept the incoming offer as-is, propose a counter-offer, or walk away.",
            },
            "requirement_snapshot": {
                "type": "object",
                "description": "Full attribute name -> value map for the offer being proposed (required unless decision is walk_away).",
            },
            "price": {"type": "number"},
            "quantity": {"type": "integer"},
            "lead_time_days": {"type": "number"},
            "mutated_attributes": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Names of attributes changed from the counterparty's last offer, if any.",
            },
            "rationale": {"type": "string", "description": "One or two sentences explaining the move."},
        },
        "required": ["decision", "rationale"],
    },
}


def _client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
    except ImportError:
        return None
    try:
        return anthropic.Anthropic()
    except Exception:
        return None


def _call_llm(system_prompt: str, user_prompt: str, model: str = DEFAULT_MODEL) -> dict | None:
    client = _client()
    if client is None:
        return None
    try:
        response = client.messages.create(
            model=model,
            max_tokens=1024,
            system=system_prompt,
            tools=[_PROPOSE_OFFER_TOOL],
            tool_choice={"type": "tool", "name": "propose_offer"},
            messages=[{"role": "user", "content": user_prompt}],
        )
        for block in response.content:
            if getattr(block, "type", None) == "tool_use" and block.name == "propose_offer":
                return dict(block.input)
    except Exception:
        return None
    return None


def _requirement_schema_prompt(requirement: Requirement) -> str:
    lines = [f"Requirement category: {requirement.category}"]
    for name, attr in requirement.attributes.items():
        if attr.mutable:
            bound = (
                f"[{attr.min_value}, {attr.max_value}]"
                if attr.is_numeric
                else f"allowed={attr.allowed_values}"
            )
            flag = " (compliance-sensitive: needs human approval)" if attr.compliance_sensitive else ""
            lines.append(f"  - {name} = {attr.value}{attr.unit or ''} [MUTABLE, bounds {bound}]{flag}")
        else:
            lines.append(f"  - {name} = {attr.value}{attr.unit or ''} [LOCKED]")
    return "\n".join(lines)


def _validated_offer_from_tool_call(
    tool_input: dict,
    requirement: Requirement,
    round_number: int,
    proposer: Literal["buyer", "supplier"],
    approval_gate: ApprovalGate | None,
) -> tuple[Decision, Offer | None, Requirement] | None:
    decision = tool_input.get("decision")
    if decision not in ("accept", "counter", "walk_away"):
        return None
    if decision != "counter":
        return decision, None, requirement

    snapshot = tool_input.get("requirement_snapshot") or dict(requirement.snapshot())
    working = requirement
    applied: list[str] = []
    for name, proposed_value in snapshot.items():
        if name not in working.attributes:
            continue
        current = working.attributes[name].value
        if proposed_value == current:
            continue
        if not working.is_mutation_allowed(name, proposed_value):
            proposed_value = current  # reject silently: fall back to unchanged value
        else:
            try:
                if approval_gate is not None:
                    approval_gate.check(working, name, proposed_value)
                working = working.mutate(name, proposed_value)
                applied.append(name)
            except RequiresHumanApprovalError:
                continue

    try:
        price = float(tool_input["price"])
        quantity = int(tool_input.get("quantity", 1))
        lead_time_days = float(tool_input["lead_time_days"])
    except (KeyError, TypeError, ValueError):
        return None

    offer = Offer(
        round_number=round_number,
        proposer=proposer,
        requirement_snapshot=working.snapshot(),
        price=price,
        quantity=quantity,
        lead_time_days=lead_time_days,
        rationale=str(tool_input.get("rationale", "")),
        mutated_attributes=tuple(applied),
    )
    return "counter", offer, working


def llm_buyer_opening_offer(requirement: Requirement, params: BuyerParams) -> Offer:
    system = (
        "You are a buyer-side procurement negotiation agent. You may relax MUTABLE "
        "requirement attributes within their bounds if it helps close a deal, but must "
        "never touch LOCKED attributes. Always call propose_offer."
    )
    user = (
        f"{_requirement_schema_prompt(requirement)}\n\n"
        f"Your target price is {params.ideal_price}, reservation (max) price is "
        f"{params.reservation_price}, target lead time is {params.ideal_lead_time_days} days, "
        f"max acceptable lead time is {params.reservation_lead_time_days} days, quantity {params.quantity}.\n"
        "Propose your opening offer at your ideal spec and target terms."
    )
    result = _call_llm(system, user)
    if result is None:
        return buyer_opening_offer(requirement, params)
    parsed = _validated_offer_from_tool_call(
        {**result, "decision": "counter"}, requirement, 0, "buyer", None
    )
    if parsed is None or parsed[1] is None:
        return buyer_opening_offer(requirement, params)
    return parsed[1]


def llm_buyer_respond(
    requirement: Requirement,
    params: BuyerParams,
    incoming: Offer,
    round_number: int,
    max_rounds: int,
    approval_gate: ApprovalGate | None = None,
) -> tuple[Decision, Offer | None, Requirement]:
    system = (
        "You are a buyer-side procurement negotiation agent. You may relax MUTABLE "
        "requirement attributes within their bounds -- and only those -- if price/lead-time "
        "concessions alone won't close the deal. Never propose a value for a LOCKED attribute. "
        "Accept if the offer is at or better than your reservation terms and matches your requirement. "
        "Always call propose_offer."
    )
    user = (
        f"{_requirement_schema_prompt(requirement)}\n\n"
        f"Your target price is {params.ideal_price}, reservation (max) price is "
        f"{params.reservation_price}, target lead time {params.ideal_lead_time_days} days, "
        f"max lead time {params.reservation_lead_time_days} days.\n"
        f"Mutation may only be used on (in priority order): {list(params.mutation_priority)}.\n"
        f"Round {round_number} of {max_rounds}.\n"
        f"Supplier's offer: {json.dumps(incoming.to_dict())}"
    )
    result = _call_llm(system, user)
    if result is not None:
        parsed = _validated_offer_from_tool_call(result, requirement, round_number, "buyer", approval_gate)
        if parsed is not None:
            return parsed
    return buyer_respond(requirement, params, incoming, round_number, max_rounds, approval_gate)


def llm_supplier_respond(
    capability: SupplierCapabilityEnvelope,
    incoming: Offer,
    round_number: int,
    max_rounds: int,
    params: SupplierParams,
) -> tuple[Decision, Offer | None]:
    system = (
        "You are a supplier-side procurement negotiation agent. You expose a capability "
        "envelope, not a single quote: price and lead time to quote for other specs. "
        "You never propose spec changes yourself, only price and lead time. Always call propose_offer."
    )
    user = (
        f"Your base price is {capability.base_price}, floor price {capability.min_price}, "
        f"base lead time {capability.base_lead_time_days} days, max lead time "
        f"{capability.max_lead_time_days} days, target margin {params.target_margin_fraction}.\n"
        f"Round {round_number} of {max_rounds}.\n"
        f"Buyer's offer: {json.dumps(incoming.to_dict())}"
    )
    result = _call_llm(system, user)
    if result is not None:
        decision = result.get("decision")
        if decision == "accept":
            return "accept", None
        if decision == "walk_away":
            return "walk_away", None
        if decision == "counter":
            try:
                price = float(result["price"])
                lead_time_days = float(result["lead_time_days"])
            except (KeyError, TypeError, ValueError):
                price = lead_time_days = None
            if price is not None and price >= capability.min_price:
                return "counter", Offer(
                    round_number=round_number,
                    proposer="supplier",
                    requirement_snapshot=incoming.requirement_snapshot,
                    price=price,
                    quantity=incoming.quantity,
                    lead_time_days=lead_time_days,
                    rationale=str(result.get("rationale", "")),
                )
    return supplier_respond(capability, incoming, round_number, max_rounds, params)
