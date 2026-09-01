"""Buyer and supplier agents: stateful wrappers around a policy backend.

`backend="rule"` (the default, and the only one exercised by the test
suite) uses the deterministic strategies in `reqmorph.policy`.
`backend="llm"` delegates to `reqmorph.llm_policy`, which itself falls back
to the rule-based strategy if no LLM is configured or reachable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from reqmorph.capability import SupplierCapabilityEnvelope
from reqmorph.guardrail import ApprovalGate
from reqmorph.offer import Offer
from reqmorph.policy import BuyerParams, Decision, SupplierParams, buyer_opening_offer, buyer_respond, supplier_respond
from reqmorph.schema import Requirement

Backend = Literal["rule", "llm"]


@dataclass
class BuyerAgent:
    """Buyer Agent Layer: holds the base requirement + bounded mutation rules."""

    agent_id: str
    requirement: Requirement
    params: BuyerParams
    approval_gate: ApprovalGate | None = None
    backend: Backend = "rule"
    history: list[Offer] = field(default_factory=list)

    def opening_offer(self) -> Offer:
        if self.backend == "llm":
            from reqmorph.llm_policy import llm_buyer_opening_offer

            offer = llm_buyer_opening_offer(self.requirement, self.params)
        else:
            offer = buyer_opening_offer(self.requirement, self.params)
        self.history.append(offer)
        return offer

    def respond(self, incoming: Offer, round_number: int, max_rounds: int) -> tuple[Decision, Offer | None]:
        if self.backend == "llm":
            from reqmorph.llm_policy import llm_buyer_respond

            decision, counter, new_requirement = llm_buyer_respond(
                self.requirement, self.params, incoming, round_number, max_rounds, self.approval_gate
            )
        else:
            decision, counter, new_requirement = buyer_respond(
                self.requirement, self.params, incoming, round_number, max_rounds, self.approval_gate
            )
        self.requirement = new_requirement
        if counter is not None:
            self.history.append(counter)
        return decision, counter


@dataclass
class SupplierAgent:
    """Supplier Agent Layer: exposes a capability envelope, not a single quote."""

    agent_id: str
    capability: SupplierCapabilityEnvelope
    params: SupplierParams = field(default_factory=SupplierParams)
    backend: Backend = "rule"
    history: list[Offer] = field(default_factory=list)

    def respond(self, incoming: Offer, round_number: int, max_rounds: int) -> tuple[Decision, Offer | None]:
        if self.backend == "llm":
            from reqmorph.llm_policy import llm_supplier_respond

            decision, counter = llm_supplier_respond(
                self.capability, incoming, round_number, max_rounds, self.params
            )
        else:
            decision, counter = supplier_respond(self.capability, incoming, round_number, max_rounds, self.params)
        if counter is not None:
            self.history.append(counter)
        return decision, counter
