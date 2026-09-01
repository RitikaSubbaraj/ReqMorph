import pytest

from reqmorph.schema import (
    MutationBoundsError,
    MutationNotAllowedError,
    Requirement,
    RequirementAttribute,
    UnknownAttributeError,
)


def make_requirement() -> Requirement:
    return Requirement(
        requirement_id="req-1",
        category="electronics_subassembly",
        attributes={
            "tolerance_percent": RequirementAttribute(
                name="tolerance_percent",
                value=1.0,
                unit="%",
                mutable=True,
                min_value=1.0,
                max_value=3.0,
            ),
            "material_grade": RequirementAttribute(name="material_grade", value="A", mutable=False),
            "coating": RequirementAttribute(
                name="coating",
                value="standard",
                mutable=True,
                allowed_values=("standard", "enhanced"),
                compliance_sensitive=True,
            ),
        },
    )


def test_mutable_and_locked_attribute_classification():
    req = make_requirement()
    assert "tolerance_percent" in req.mutable_attributes
    assert "coating" in req.mutable_attributes
    assert "material_grade" in req.locked_attributes
    assert req.compliance_sensitive_attributes == ("coating",)


def test_mutation_within_bounds_is_allowed():
    req = make_requirement()
    mutated = req.mutate("tolerance_percent", 2.5)
    assert mutated.attributes["tolerance_percent"].value == 2.5
    assert req.attributes["tolerance_percent"].value == 1.0  # original untouched (immutable dataclass)


def test_mutation_outside_bounds_is_rejected():
    req = make_requirement()
    with pytest.raises(MutationBoundsError):
        req.mutate("tolerance_percent", 5.0)


def test_mutation_of_locked_attribute_is_rejected():
    req = make_requirement()
    with pytest.raises(MutationNotAllowedError):
        req.mutate("material_grade", "B")


def test_categorical_mutation_outside_allowed_values_is_rejected():
    req = make_requirement()
    with pytest.raises(MutationBoundsError):
        req.mutate("coating", "premium")


def test_mutation_of_unknown_attribute_raises():
    req = make_requirement()
    with pytest.raises(UnknownAttributeError):
        req.mutate("nonexistent", 1)


def test_is_mutation_allowed_does_not_raise():
    req = make_requirement()
    assert req.is_mutation_allowed("tolerance_percent", 2.0) is True
    assert req.is_mutation_allowed("tolerance_percent", 10.0) is False
    assert req.is_mutation_allowed("material_grade", "B") is False


def test_snapshot_reflects_current_values():
    req = make_requirement()
    snap = req.snapshot()
    assert snap == {"tolerance_percent": 1.0, "material_grade": "A", "coating": "standard"}


def test_attribute_value_out_of_declared_bounds_rejected_at_construction():
    with pytest.raises(ValueError):
        RequirementAttribute(name="x", value=10.0, mutable=True, min_value=0.0, max_value=5.0)
