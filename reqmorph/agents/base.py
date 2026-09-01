"""Shared types for buyer/supplier negotiation policies.

Any concrete policy (rule-based or LLM-backed) implements ``BuyerPolicy`` or
``SupplierPolicy`` against these same types, so the negotiation engine and
evaluation harness are agnostic to which policy implementation is plugged
in (Objective 6: comparing a requirement-mutable policy against a
price-only baseline under identical conditions).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from reqmorph.capability import CapabilityEnvelope
from reqmorph.market import MarketState
from reqmorph.schema import MutationProposal, RequirementSchema


class WalkAway(Exception):
    """Raised by a policy when it determines no further negotiation can succeed."""


@dataclass
class Offer:
    round_num: int
    proposer: str  # "buyer" | "supplier"
    requirement: RequirementSchema
    price: float
    lead_time_days: float
    rationale: str = ""


@dataclass
class NegotiationState:
    round_num: int
    market_state: MarketState
    history: list[Offer] = field(default_factory=list)
    mutations_applied: list[MutationProposal] = field(default_factory=list)
    mutations_blocked: list[MutationProposal] = field(default_factory=list)


class BuyerPolicy(ABC):
    max_budget: float

    @abstractmethod
    def open(self, requirement: RequirementSchema, market_state: MarketState) -> Offer: ...

    @abstractmethod
    def respond(self, state: NegotiationState, supplier_offer: Offer) -> Offer | None:
        """Return a counter-Offer, or None to accept ``supplier_offer``. May raise WalkAway."""


class SupplierPolicy(ABC):
    envelope: CapabilityEnvelope

    @abstractmethod
    def respond(self, state: NegotiationState, buyer_offer: Offer) -> Offer | None:
        """Return a counter-Offer, or None to accept ``buyer_offer``. May raise WalkAway."""
