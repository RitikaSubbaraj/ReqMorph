"""LLM policy tests: verify the fallback path since no ANTHROPIC_API_KEY is
configured in the test environment. Exercising the live Anthropic call path
is intentionally out of scope for automated tests (see PROGRESS.md)."""

import os

import pytest

from reqmorph.capability import SupplierCapabilityEnvelope
from reqmorph.llm_policy import llm_buyer_opening_offer, llm_buyer_respond, llm_supplier_respond
from reqmorph.offer import Offer
from reqmorph.policy import BuyerParams, SupplierParams
from reqmorph.schema import Requirement, RequirementAttribute


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def make_requirement() -> Requirement:
    return Requirement(
        requirement_id="req-1",
        category="test",
        attributes={
            "tolerance_percent": RequirementAttribute(
                name="tolerance_percent", value=1.0, mutable=True, min_value=1.0, max_value=3.0
            ),
        },
    )


def test_llm_buyer_opening_offer_falls_back_without_api_key():
    req = make_requirement()
    params = BuyerParams(
        ideal_price=10.0,
        reservation_price=15.0,
        ideal_lead_time_days=10,
        reservation_lead_time_days=15,
        quantity=10,
        mutation_priority=("tolerance_percent",),
        ideal_snapshot=req.snapshot(),
    )
    offer = llm_buyer_opening_offer(req, params)
    assert offer.price == params.ideal_price


def test_llm_buyer_respond_falls_back_without_api_key():
    req = make_requirement()
    params = BuyerParams(
        ideal_price=10.0,
        reservation_price=15.0,
        ideal_lead_time_days=10,
        reservation_lead_time_days=15,
        quantity=10,
        mutation_priority=("tolerance_percent",),
        ideal_snapshot=req.snapshot(),
    )
    incoming = Offer(1, "supplier", req.snapshot(), price=11.0, quantity=10, lead_time_days=10)
    decision, counter, _ = llm_buyer_respond(req, params, incoming, round_number=1, max_rounds=10)
    assert decision == "accept"


def test_llm_supplier_respond_falls_back_without_api_key():
    env = SupplierCapabilityEnvelope(
        supplier_id="s", base_price=10.0, base_lead_time_days=10.0, min_price=8.0, max_lead_time_days=20.0
    )
    incoming = Offer(1, "buyer", {}, price=15.0, quantity=10, lead_time_days=10.0)
    decision, counter = llm_supplier_respond(env, incoming, round_number=1, max_rounds=10, params=SupplierParams())
    assert decision == "accept"
