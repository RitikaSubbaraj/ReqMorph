"""Formal requirement schema: mutable vs. locked attributes, with mutation bounds.

This is the core research artifact for Objective 1 ("formalize a joint
requirement-terms negotiation space ... with bounded, rule-governed
requirement mutation"). A `Requirement` is a bundle of named attributes,
each of which is either:

  - locked: the value can never change during negotiation, or
  - mutable: the value may change, but only within `min_value`/`max_value`
    (numeric attributes) or `allowed_values` (categorical attributes).

Attributes can additionally be flagged `compliance_sensitive`, meaning any
proposed mutation to them must pass through the human-approval guardrail
(see `reqmorph.guardrail`) rather than being auto-applied by an agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping, Union

Numeric = Union[int, float]
AttrValue = Union[Numeric, str]


class MutationError(Exception):
    """Base class for rejected requirement mutations."""


class MutationNotAllowedError(MutationError):
    """Raised when a mutation is attempted on a locked attribute."""


class MutationBoundsError(MutationError):
    """Raised when a mutation targets a value outside the declared bounds."""


class UnknownAttributeError(MutationError):
    """Raised when a mutation targets an attribute the requirement doesn't have."""


@dataclass(frozen=True)
class RequirementAttribute:
    """A single negotiable-or-not attribute of a requirement.

    Numeric attributes use `min_value`/`max_value`; categorical attributes
    use `allowed_values`. An attribute with `mutable=False` ignores both.
    """

    name: str
    value: AttrValue
    unit: str | None = None
    mutable: bool = False
    min_value: Numeric | None = None
    max_value: Numeric | None = None
    allowed_values: tuple[str, ...] | None = None
    compliance_sensitive: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.value, (int, float)) and not isinstance(self.value, bool):
            if self.min_value is not None and self.value < self.min_value:
                raise ValueError(f"{self.name}: initial value below min_value")
            if self.max_value is not None and self.value > self.max_value:
                raise ValueError(f"{self.name}: initial value above max_value")

    @property
    def is_numeric(self) -> bool:
        return isinstance(self.value, (int, float)) and not isinstance(self.value, bool)

    def validate_mutation(self, new_value: AttrValue) -> None:
        """Raise a `MutationError` if `new_value` is not a legal mutation."""
        if not self.mutable:
            raise MutationNotAllowedError(
                f"attribute '{self.name}' is locked and cannot be mutated"
            )
        if self.is_numeric:
            if not isinstance(new_value, (int, float)) or isinstance(new_value, bool):
                raise MutationBoundsError(f"{self.name}: expected a numeric value")
            if self.min_value is not None and new_value < self.min_value:
                raise MutationBoundsError(
                    f"{self.name}: {new_value} is below min_value={self.min_value}"
                )
            if self.max_value is not None and new_value > self.max_value:
                raise MutationBoundsError(
                    f"{self.name}: {new_value} is above max_value={self.max_value}"
                )
        else:
            if self.allowed_values is not None and new_value not in self.allowed_values:
                raise MutationBoundsError(
                    f"{self.name}: '{new_value}' not in allowed_values={self.allowed_values}"
                )

    def with_value(self, new_value: AttrValue) -> "RequirementAttribute":
        self.validate_mutation(new_value)
        return replace(self, value=new_value)

    def bounds_fraction(self, value: Numeric) -> float:
        """Where `value` sits between min_value and max_value, as a 0..1 fraction.

        Used by negotiation policies to compute step sizes and by utility
        functions to normalize spec deviation. Returns 0.5 if bounds are
        undefined (nothing to normalize against).
        """
        if self.min_value is None or self.max_value is None or self.max_value == self.min_value:
            return 0.5
        return (value - self.min_value) / (self.max_value - self.min_value)


@dataclass(frozen=True)
class Requirement:
    """A complete, versionable requirement specification."""

    requirement_id: str
    category: str
    attributes: Mapping[str, RequirementAttribute] = field(default_factory=dict)

    def __getitem__(self, name: str) -> RequirementAttribute:
        return self.attributes[name]

    def snapshot(self) -> dict[str, AttrValue]:
        """Plain name -> value dict, suitable for embedding in an `Offer`."""
        return {name: attr.value for name, attr in self.attributes.items()}

    @property
    def mutable_attributes(self) -> tuple[str, ...]:
        return tuple(n for n, a in self.attributes.items() if a.mutable)

    @property
    def locked_attributes(self) -> tuple[str, ...]:
        return tuple(n for n, a in self.attributes.items() if not a.mutable)

    @property
    def compliance_sensitive_attributes(self) -> tuple[str, ...]:
        return tuple(n for n, a in self.attributes.items() if a.compliance_sensitive)

    def mutate(self, name: str, new_value: AttrValue) -> "Requirement":
        """Return a new `Requirement` with `name` set to `new_value`.

        Raises `MutationError` (never silently clamps) if the mutation is
        not permitted, so callers -- including negotiation policies -- must
        handle rejection explicitly rather than accidentally producing an
        invalid spec.
        """
        if name not in self.attributes:
            raise UnknownAttributeError(f"requirement has no attribute '{name}'")
        new_attrs = dict(self.attributes)
        new_attrs[name] = self.attributes[name].with_value(new_value)
        return replace(self, attributes=new_attrs)

    def is_mutation_allowed(self, name: str, new_value: AttrValue) -> bool:
        try:
            self.attributes[name].validate_mutation(new_value)
            return True
        except MutationError:
            return False
