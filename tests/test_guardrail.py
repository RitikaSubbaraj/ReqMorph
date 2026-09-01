from reqmorph.guardrail import Guardrail, auto_approve, auto_reject
from reqmorph.schema import MutationBound, RequirementAttribute, RequirementSchema


def make_schema() -> RequirementSchema:
    attrs = [
        RequirementAttribute(
            name="material_grade",
            value="A",
            flagged_sensitive=True,
            bound=MutationBound(allowed_values=frozenset({"A", "B"})),
        ),
        RequirementAttribute(
            name="quantity",
            value=100.0,
            bound=MutationBound(min_value=50.0, max_value=100.0),
        ),
    ]
    return RequirementSchema.build("item", "packaging", attrs)


def test_non_sensitive_mutation_auto_allowed_by_default():
    schema = make_schema()
    guardrail = Guardrail()  # default fail-closed callback
    proposal = schema.propose_mutation("quantity", 60.0)
    decision = guardrail.review(proposal)
    assert decision.allowed is True


def test_sensitive_mutation_fails_closed_by_default():
    schema = make_schema()
    guardrail = Guardrail()  # auto_reject default
    proposal = schema.propose_mutation("material_grade", "B")
    decision = guardrail.review(proposal)
    assert decision.allowed is False


def test_sensitive_mutation_allowed_with_explicit_approval_callback():
    schema = make_schema()
    guardrail = Guardrail(approval_callback=auto_approve)
    proposal = schema.propose_mutation("material_grade", "B")
    decision = guardrail.review(proposal)
    assert decision.allowed is True


def test_decisions_are_logged():
    schema = make_schema()
    guardrail = Guardrail(approval_callback=auto_reject)
    guardrail.review(schema.propose_mutation("material_grade", "B"))
    guardrail.review(schema.propose_mutation("quantity", 60.0))
    assert len(guardrail.log) == 2
