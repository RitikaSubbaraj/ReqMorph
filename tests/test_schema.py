import pytest

from reqmorph.schema import (
    MutationBound,
    RequirementAttribute,
    RequirementMutationError,
    RequirementSchema,
)


def make_schema() -> RequirementSchema:
    attrs = [
        RequirementAttribute(
            name="tolerance_mm",
            value=0.05,
            bound=MutationBound(min_value=0.05, max_value=0.2, max_step=0.2),
        ),
        RequirementAttribute(
            name="material_grade",
            value="A",
            flagged_sensitive=True,
            bound=MutationBound(allowed_values=frozenset({"A", "B"})),
        ),
        RequirementAttribute(name="certification", value="AS9100", locked=True),
    ]
    return RequirementSchema.build("item1", "electronics_subassembly", attrs)


def test_locked_attribute_requires_no_bound():
    RequirementAttribute(name="cert", value="X", locked=True)  # should not raise


def test_mutable_attribute_without_bound_raises():
    with pytest.raises(ValueError):
        RequirementAttribute(name="x", value=1.0)


def test_mutable_attributes_excludes_locked():
    schema = make_schema()
    assert set(schema.mutable_attributes()) == {"tolerance_mm", "material_grade"}


def test_propose_mutation_within_bound_ok():
    schema = make_schema()
    proposal = schema.propose_mutation("tolerance_mm", 0.15)
    assert proposal.old_value == 0.05
    assert proposal.new_value == 0.15
    assert proposal.requires_approval is False


def test_propose_mutation_out_of_bound_raises():
    schema = make_schema()
    with pytest.raises(RequirementMutationError):
        schema.propose_mutation("tolerance_mm", 10.0)


def test_propose_mutation_on_locked_attribute_raises():
    schema = make_schema()
    with pytest.raises(RequirementMutationError):
        schema.propose_mutation("certification", "ISO9001")


def test_flagged_sensitive_mutation_requires_approval():
    schema = make_schema()
    proposal = schema.propose_mutation("material_grade", "B")
    assert proposal.requires_approval is True


def test_apply_mutation_returns_new_immutable_copy():
    schema = make_schema()
    proposal = schema.propose_mutation("tolerance_mm", 0.15)
    mutated = schema.apply_mutation(proposal)
    assert schema.get("tolerance_mm") == 0.05  # original untouched
    assert mutated.get("tolerance_mm") == 0.15
    assert mutated.version == schema.version + 1


def test_categorical_bound_rejects_disallowed_value():
    schema = make_schema()
    with pytest.raises(RequirementMutationError):
        schema.propose_mutation("material_grade", "Z")
