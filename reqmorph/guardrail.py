"""Human-approval guardrail for safety/compliance-sensitive requirement mutations.

Implements Research Objective 5. Any ``MutationProposal`` whose attribute is
``flagged_sensitive`` (set in the RequirementSchema, e.g. a certification
tolerance) must be routed through an approval callback before the
negotiation engine is allowed to commit it. The default callback
auto-rejects (fail-closed) so an unattended run never silently commits a
sensitive mutation; a human-in-the-loop deployment supplies its own
callback (e.g. a CLI prompt, a Slack approval workflow).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from reqmorph.schema import MutationProposal

ApprovalCallback = Callable[[MutationProposal], bool]


def auto_reject(_: MutationProposal) -> bool:
    """Fail-closed default: sensitive mutations are rejected unless a human approves."""
    return False


def auto_approve(_: MutationProposal) -> bool:
    """Convenience callback for tests/demos where every sensitive mutation is approved."""
    return True


@dataclass
class GuardrailDecision:
    proposal: MutationProposal
    allowed: bool
    reason: str


@dataclass
class Guardrail:
    """Gate that every mutation proposal must pass before ``apply_mutation``."""

    approval_callback: ApprovalCallback = auto_reject
    log: list[GuardrailDecision] = field(default_factory=list)

    def review(self, proposal: MutationProposal) -> GuardrailDecision:
        if not proposal.requires_approval:
            decision = GuardrailDecision(proposal, allowed=True, reason="not sensitive; auto-allowed")
        else:
            approved = self.approval_callback(proposal)
            reason = "human approval granted" if approved else "human approval denied or unavailable"
            decision = GuardrailDecision(proposal, allowed=approved, reason=reason)
        self.log.append(decision)
        return decision
