"""Requirement schema: mutable vs. locked attributes with bounded mutation rules.

Implements Research Objective 1 — a joint requirement-terms negotiation space
where the requirement is a first-class, boundedly-mutable object rather than
a fixed input to the negotiation.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Union

AttrValue = Union[float, int, str, bool]


class RequirementMutationError(ValueError):
    """Raised when a proposed mutation violates the attribute's bounds or lock status."""


@dataclass(frozen=True)
class MutationBound:
    """Legal range for mutating a single attribute.

    Numeric attributes use ``min_value``/``max_value``/``max_step``.
    Categorical attributes use ``allowed_values`` instead (leave numeric
    fields as ``None``).
    """

    min_value: float | None = None
    max_value: float | None = None
    max_step: float | None = None  # largest single-proposal delta allowed
    allowed_values: frozenset[str] | None = None

    def permits(self, old_value: AttrValue, new_value: AttrValue) -> bool:
        if self.allowed_values is not None:
            return new_value in self.allowed_values
        if not isinstance(new_value, (int, float)) or not isinstance(old_value, (int, float)):
            return False
        if self.min_value is not None and new_value < self.min_value:
            return False
        if self.max_value is not None and new_value > self.max_value:
            return False
        if self.max_step is not None and abs(new_value - old_value) > self.max_step:
            return False
        return True


@dataclass(frozen=True)
class RequirementAttribute:
    """A single spec attribute: a name/value pair plus its mutation policy.

    ``locked`` attributes can never be proposed as a mutation (e.g. a
    regulatory certification requirement). ``flagged_sensitive`` attributes
    *can* mutate but any such proposal must clear the human-approval
    guardrail (see ``reqmorph.guardrail``) before it is committed.
    """

    name: str
    value: AttrValue
    unit: str | None = None
    locked: bool = False
    flagged_sensitive: bool = False
    bound: MutationBound | None = None

    def __post_init__(self) -> None:
        if not self.locked and self.bound is None:
            raise ValueError(f"attribute '{self.name}' is mutable but has no MutationBound")


@dataclass
class MutationProposal:
    attribute: str
    old_value: AttrValue
    new_value: AttrValue
    requires_approval: bool


@dataclass
class RequirementSchema:
    """A named, versioned bundle of requirement attributes for one procurement item."""

    item_id: str
    category: str
    attributes: dict[str, RequirementAttribute] = field(default_factory=dict)
    version: int = 0

    @classmethod
    def build(cls, item_id: str, category: str, attrs: list[RequirementAttribute]) -> "RequirementSchema":
        return cls(item_id=item_id, category=category, attributes={a.name: a for a in attrs})

    def get(self, name: str) -> AttrValue:
        return self.attributes[name].value

    def mutable_attributes(self) -> list[str]:
        return [name for name, attr in self.attributes.items() if not attr.locked]

    def propose_mutation(self, name: str, new_value: AttrValue) -> MutationProposal:
        """Validate a candidate mutation against this attribute's bound/lock status.

        Raises RequirementMutationError if the attribute is locked or the new
        value falls outside its declared mutation bound. Does NOT apply the
        mutation — see ``apply_mutation``.
        """
        if name not in self.attributes:
            raise RequirementMutationError(f"unknown attribute '{name}'")
        attr = self.attributes[name]
        if attr.locked:
            raise RequirementMutationError(
                f"attribute '{name}' is locked and cannot be mutated (safety/compliance boundary)"
            )
        assert attr.bound is not None
        if not attr.bound.permits(attr.value, new_value):
            raise RequirementMutationError(
                f"proposed value {new_value!r} for '{name}' violates its mutation bound {attr.bound!r}"
            )
        return MutationProposal(
            attribute=name,
            old_value=attr.value,
            new_value=new_value,
            requires_approval=attr.flagged_sensitive,
        )

    def apply_mutation(self, proposal: MutationProposal) -> "RequirementSchema":
        """Return a new schema with the mutation committed (does not mutate self)."""
        new_schema = copy.deepcopy(self)
        old_attr = new_schema.attributes[proposal.attribute]
        new_schema.attributes[proposal.attribute] = RequirementAttribute(
            name=old_attr.name,
            value=proposal.new_value,
            unit=old_attr.unit,
            locked=old_attr.locked,
            flagged_sensitive=old_attr.flagged_sensitive,
            bound=old_attr.bound,
        )
        new_schema.version += 1
        return new_schema

    def as_dict(self) -> dict[str, AttrValue]:
        return {name: attr.value for name, attr in self.attributes.items()}
