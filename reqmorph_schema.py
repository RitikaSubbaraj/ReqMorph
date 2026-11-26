"""
reqmorph_schema.py
==================
Core data structures for ReqMorph.

  - Every requirement has LOCKED attributes (cannot change) and
    MUTABLE attributes (negotiable within defined bounds).
  - Every supplier exposes a CAPABILITY ENVELOPE — ranges of what it
    can deliver — instead of a single fixed quote.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class MutableAttribute:
    """A requirement attribute negotiable within defined bounds."""
    base_value: float          # What the buyer ideally wants
    lower_bound: float         # Most relaxed value buyer will accept
    upper_bound: float         # Strictest value buyer will accept
    unit: str = ""
    description: str = ""

    def is_within_bounds(self, value: float) -> bool:
        return self.lower_bound <= float(value) <= self.upper_bound

    def __repr__(self) -> str:
        return (f"{self.base_value} {self.unit} "
                f"[negotiable: {self.lower_bound}-{self.upper_bound}]")


@dataclass
class RequirementSchema:
    """Procurement requirement with locked and mutable attributes."""
    name: str
    locked: Dict[str, Any] = field(default_factory=dict)
    mutable: Dict[str, MutableAttribute] = field(default_factory=dict)
    target_price: float = 0.0
    max_price: float = 0.0
    quantity: int = 1000

    def base_requirement_str(self) -> str:
        lines = [
            f"PROCUREMENT REQUIREMENT: {self.name}",
            f"  Quantity: {self.quantity} units",
            f"  Target price: {self.target_price}/unit  |  Max: {self.max_price}/unit",
            "",
            "  LOCKED attributes (cannot be changed):",
        ]
        for k, v in self.locked.items():
            lines.append(f"    - {k}: {v}")
        lines.append("")
        lines.append("  MUTABLE attributes (negotiable within bounds):")
        for k, attr in self.mutable.items():
            lines.append(f"    - {k}: {attr}")
        return "\n".join(lines)

    def is_valid_mutation(self, mutations: Dict[str, Any]) -> Tuple[bool, str]:
        for key, value in mutations.items():
            if key in self.locked:
                return False, f"'{key}' is locked - cannot be mutated"
            if key in self.mutable:
                if not self.mutable[key].is_within_bounds(float(value)):
                    attr = self.mutable[key]
                    return False, (f"'{key}'={value} outside bounds "
                                   f"[{attr.lower_bound}, {attr.upper_bound}]")
        return True, "ok"

    def base_attrs_dict(self) -> Dict[str, Any]:
        d = dict(self.locked)
        for k, attr in self.mutable.items():
            d[k] = attr.base_value
        return d


@dataclass
class CapabilityEnvelope:
    """A supplier's capability RANGES, not a single quote."""
    supplier_name: str
    capabilities: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    min_price: float = 0.0
    target_price: float = 0.0
    max_capacity: int = 10000
    certifications: List[str] = field(default_factory=list)

    def capability_str(self) -> str:
        lines = [
            f"SUPPLIER: {self.supplier_name}",
            f"  Minimum acceptable price: {self.min_price}/unit",
            f"  Maximum capacity: {self.max_capacity} units",
            f"  Certifications: {', '.join(self.certifications) or 'none'}",
            "",
            "  Capability ranges (min-max I can deliver):",
        ]
        for k, (mn, mx) in self.capabilities.items():
            lines.append(f"    - {k}: {mn}-{mx}")
        return "\n".join(lines)

    def check_overlap(self, schema: RequirementSchema) -> Dict[str, bool]:
        result = {}
        for key, attr in schema.mutable.items():
            if key in self.capabilities:
                cap_min, cap_max = self.capabilities[key]
                overlap = not (attr.upper_bound < cap_min or attr.lower_bound > cap_max)
                result[key] = overlap
            else:
                result[key] = True
        return result


@dataclass
class NegotiationOffer:
    """A single offer exchanged during negotiation."""
    round_num: int
    from_agent: str
    requirement_attrs: Dict[str, Any]
    price: float
    accepted: bool = False
    rejected: bool = False
    message: str = ""


@dataclass
class NegotiationResult:
    """Complete outcome of one negotiation run."""
    scenario_name: str
    protocol: str
    deal_reached: bool
    rounds: int
    final_price: Optional[float]
    final_requirement: Optional[Dict[str, Any]]
    reason: str
    transcript: List[str] = field(default_factory=list)
