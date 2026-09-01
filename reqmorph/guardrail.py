"""Human-approval guardrail for compliance/safety-sensitive mutations.

Status: scaffold only (Objective 5 is future work per the current
methodology -- see PROGRESS.md). What exists today: any mutation touching
an attribute flagged `compliance_sensitive=True` on the `Requirement` is
intercepted here rather than silently auto-applied by a negotiation policy.
What does NOT exist yet: a real approval UI/workflow, audit logging, or
routing to a specific human reviewer -- `ApprovalGate` currently only
supports a pre-registered allow-list or an explicit synchronous callback,
which is enough to unblock automated tests but not a production guardrail.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from reqmorph.schema import Requirement


class RequiresHumanApprovalError(Exception):
    """Raised when a proposed mutation needs sign-off the gate hasn't granted."""


ApprovalCallback = Callable[[str, object, object], bool]


@dataclass
class ApprovalGate:
    """Intercepts mutations to compliance-sensitive attributes.

    `pre_approved`: attribute names for which any mutation within the
    schema's own bounds is auto-approved (e.g. for test fixtures).
    `callback`: optional synchronous function `(attr_name, old, new) -> bool`
    consulted when an attribute is not pre-approved; a human-in-the-loop
    integration would plug in a real approval workflow here.
    """

    pre_approved: frozenset[str] = field(default_factory=frozenset)
    callback: ApprovalCallback | None = None

    def check(self, requirement: Requirement, attribute_name: str, new_value: object) -> None:
        attr = requirement.attributes.get(attribute_name)
        if attr is None or not attr.compliance_sensitive:
            return
        if attribute_name in self.pre_approved:
            return
        if self.callback is not None and self.callback(attribute_name, attr.value, new_value):
            return
        raise RequiresHumanApprovalError(
            f"mutation to compliance-sensitive attribute '{attribute_name}' "
            "requires human approval before it can be applied"
        )
