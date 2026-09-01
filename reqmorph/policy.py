"""Deterministic, rule-based negotiation policies.

This is the primary, fully-tested negotiation algorithm used throughout the
current implementation: a time-dependent concession strategy (Faratin-style)
on price/lead-time, plus -- for the requirement-mutable buyer only -- a
bounded spec-relaxation step when price concessions alone stall.

`reqmorph.llm_policy` implements the same two roles as an LLM-driven
strategy using structured tool calls, and falls back to the functions in
this module whenever no LLM is configured or available.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from reqmorph.capability import InfeasibleRequirementError, SupplierCapabilityEnvelope
from reqmorph.guardrail import ApprovalGate, RequiresHumanApprovalError
from reqmorph.offer import Offer
from reqmorph.schema import Requirement

Decision = Literal["accept", "counter", "walk_away"]


def concession_fraction(round_number: int, max_rounds: int, beta: float = 1.6) -> float:
    """Time-dependent concession schedule, 0 (opening) .. 1 (reservation value).

    `beta` > 1 concedes slowly at first then faster (a "Boulware"-leaning
    curve), matching how real buyers/suppliers hold firm early and only
    move meaningfully once a deadline is close.
    """
    t = max(0.0, min(round_number / max(max_rounds, 1), 1.0))
    return t ** (1.0 / beta)


@dataclass(frozen=True)
class BuyerParams:
    """Rule-based buyer strategy configuration."""

    ideal_price: float
    reservation_price: float
    ideal_lead_time_days: float
    reservation_lead_time_days: float
    quantity: int
    mutation_priority: tuple[str, ...] = field(default_factory=tuple)
    allow_mutation: bool = True
    mutation_relaxation_step: float = 0.2  # fraction of [min,max] range per mutation attempt
    # Fixed reference point (the buyer's opening/ideal spec) used to pick a stable
    # relaxation direction per attribute so successive mutations don't oscillate
    # back and forth across the bound midpoint. Populated by the scenario builder.
    ideal_snapshot: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SupplierParams:
    """Rule-based supplier strategy configuration."""

    target_margin_fraction: float = 0.25


def buyer_opening_offer(requirement: Requirement, params: BuyerParams) -> Offer:
    return Offer(
        round_number=0,
        proposer="buyer",
        requirement_snapshot=requirement.snapshot(),
        price=params.ideal_price,
        quantity=params.quantity,
        lead_time_days=params.ideal_lead_time_days,
        rationale="Opening offer at ideal spec, target price, and target lead time.",
    )


def _next_mutation_candidate(
    requirement: Requirement,
    attribute_name: str,
    incoming: Offer,
    step: float,
    ideal_snapshot: dict[str, object],
) -> object | None:
    attr = requirement.attributes[attribute_name]
    if not attr.mutable:
        return None
    revealed = incoming.requirement_snapshot.get(attribute_name)
    if revealed is not None and revealed != attr.value and requirement.is_mutation_allowed(
        attribute_name, revealed
    ):
        return revealed
    if not attr.is_numeric or attr.min_value is None or attr.max_value is None:
        return None
    span = attr.max_value - attr.min_value
    if span == 0:
        return None
    # Direction is fixed by the buyer's original ideal value's position relative
    # to the bound midpoint, not the (already-moved) current value -- otherwise
    # successive relaxation steps would flip back and forth across the midpoint.
    reference = ideal_snapshot.get(attribute_name, attr.value)
    direction = 1 if reference <= (attr.min_value + attr.max_value) / 2 else -1
    candidate = attr.value + direction * step * span
    candidate = max(attr.min_value, min(attr.max_value, candidate))
    return candidate if candidate != attr.value else None


def buyer_respond(
    requirement: Requirement,
    params: BuyerParams,
    incoming: Offer,
    round_number: int,
    max_rounds: int,
    approval_gate: ApprovalGate | None = None,
) -> tuple[Decision, Offer | None, Requirement]:
    """Buyer's reaction to a supplier offer.

    Returns `(decision, counter_offer_or_None, requirement_after_any_mutation)`.
    The caller (BuyerAgent) is responsible for persisting the returned
    requirement as the agent's new state.
    """
    frac = concession_fraction(round_number, max_rounds)
    max_acceptable_price = params.ideal_price + (params.reservation_price - params.ideal_price) * frac
    max_acceptable_lead_time = (
        params.ideal_lead_time_days
        + (params.reservation_lead_time_days - params.ideal_lead_time_days) * frac
    )
    spec_unchanged = dict(incoming.requirement_snapshot) == dict(requirement.snapshot())

    if incoming.price <= max_acceptable_price and incoming.lead_time_days <= max_acceptable_lead_time and spec_unchanged:
        return "accept", None, requirement

    # Note: round_number reaches max_rounds on the final iteration of the
    # engine's loop, so both agents still get a chance to make their
    # fullest-concession move on that round; the engine itself reports
    # NO_DEAL_MAX_ROUNDS if neither side accepts by then.
    counter_price = max_acceptable_price
    counter_lead_time = max_acceptable_lead_time
    working_requirement = requirement
    mutated: tuple[str, ...] = ()

    price_gap = incoming.price - counter_price
    stalled_on_price = price_gap > counter_price * 0.05
    if params.allow_mutation and stalled_on_price and round_number >= 2:
        for attr_name in params.mutation_priority:
            candidate = _next_mutation_candidate(
                working_requirement,
                attr_name,
                incoming,
                params.mutation_relaxation_step,
                params.ideal_snapshot,
            )
            if candidate is None:
                continue
            try:
                if approval_gate is not None:
                    approval_gate.check(working_requirement, attr_name, candidate)
                working_requirement = working_requirement.mutate(attr_name, candidate)
            except RequiresHumanApprovalError:
                continue
            mutated = (attr_name,)
            break

    counter = Offer(
        round_number=round_number,
        proposer="buyer",
        requirement_snapshot=working_requirement.snapshot(),
        price=counter_price,
        quantity=params.quantity,
        lead_time_days=counter_lead_time,
        rationale=(
            f"Conceding toward reservation price (round {round_number}/{max_rounds})."
            + (f" Relaxed '{mutated[0]}' to fit supplier's revealed capability." if mutated else "")
        ),
        mutated_attributes=mutated,
    )
    return "counter", counter, working_requirement


def supplier_respond(
    capability: SupplierCapabilityEnvelope,
    incoming: Offer,
    round_number: int,
    max_rounds: int,
    params: SupplierParams,
) -> tuple[Decision, Offer | None]:
    """Supplier's reaction to a buyer offer, priced off its capability envelope."""
    try:
        floor_price, floor_lead_time = capability.quote_for(incoming.requirement_snapshot)
    except InfeasibleRequirementError:
        return "walk_away", None

    frac = concession_fraction(round_number, max_rounds)
    ask_price = floor_price * (1 + params.target_margin_fraction * (1 - frac))

    if incoming.price >= ask_price and incoming.lead_time_days >= floor_lead_time:
        return "accept", None

    counter = Offer(
        round_number=round_number,
        proposer="supplier",
        requirement_snapshot=incoming.requirement_snapshot,
        price=ask_price,
        quantity=incoming.quantity,
        lead_time_days=floor_lead_time,
        rationale=(
            f"Quote for requested spec: floor price {floor_price:.2f}, "
            f"asking with {params.target_margin_fraction * (1 - frac) * 100:.0f}% margin."
        ),
    )
    return "counter", counter
