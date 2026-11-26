"""
reqmorph_gemini_agents.py
=========================
LLM agents backed by Gemini (google-genai SDK).

Three agents:
  buyer_agent_reqmorph  - may propose spec variants within mutable bounds
  buyer_agent_baseline  - spec FIXED at ideal; price-only negotiation
  supplier_agent        - responds within its capability envelope

Setup:
    pip install google-genai
    $env:GOOGLE_API_KEY="your_key"     (PowerShell)
    export GOOGLE_API_KEY="your_key"   (Mac/Linux)

Note: the older `google-generativeai` package was archived in May 2026.
This module uses the current `google-genai` SDK.
"""

import json
import os
import re
import time
from typing import List, Optional

from google import genai

from reqmorph_schema import (
    CapabilityEnvelope,
    NegotiationOffer,
    RequirementSchema,
)

MODEL = "gemini-2.5-flash"
_client = None


def get_client():
    """Lazy client creation so importing this module never needs a key."""
    global _client
    if _client is None:
        key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError(
                "No API key found. Set GOOGLE_API_KEY in your environment."
            )
        _client = genai.Client(api_key=key)
    return _client


# ── LLM call with retry ────────────────────────────────────────────────────

def _llm(prompt: str, max_retries: int = 6) -> str:
    """
    Call Gemini with exponential backoff on rate limits.
    Free tier has per-minute limits, so retries matter.
    """
    client = get_client()
    delay = 5.0
    last_err = None

    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=MODEL,
                contents=prompt,
            )
            return (resp.text or "").strip()
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            # Rate limit / quota / transient - back off and retry
            if any(t in msg for t in ("429", "quota", "rate", "resource_exhausted",
                                      "503", "unavailable", "timeout")):
                time.sleep(delay)
                delay *= 2
                continue
            raise
    raise RuntimeError(f"LLM call failed after {max_retries} retries: {last_err}")


def _parse_json(raw: str) -> Optional[dict]:
    """Extract the first JSON object from an LLM response."""
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return None


# ── Buyer agent: ReqMorph ──────────────────────────────────────────────────

def buyer_agent_reqmorph(
    schema: RequirementSchema,
    supplier_offer: Optional[NegotiationOffer],
    round_num: int,
    history: List[str],
) -> NegotiationOffer:
    """Buyer that MAY relax mutable attributes within their bounds."""

    bounds = ", ".join(
        f"{k}: [{v.lower_bound}, {v.upper_bound}] (ideal {v.base_value})"
        for k, v in schema.mutable.items()
    )
    hist = "\n".join(history[-6:]) if history else "No prior rounds."

    if supplier_offer is None:
        prompt = f"""You are a BUYER procurement agent.

{schema.base_requirement_str()}

Round 1. Send your opening offer at your ideal specification values.

Reply with ONLY a JSON object, no other text:
{{"requirement_attrs": {json.dumps(schema.base_attrs_dict())},
 "price_offer": {schema.target_price},
 "message": "short message",
 "accept": false, "reject": false}}"""
    else:
        prompt = f"""You are a BUYER procurement agent. You MAY relax mutable
specification attributes within their bounds if that is what makes a deal possible.

{schema.base_requirement_str()}

History:
{hist}

Supplier's latest offer:
  attributes: {json.dumps(supplier_offer.requirement_attrs)}
  price: {supplier_offer.price}
  message: "{supplier_offer.message}"

Round {round_num} of 6. Decide:
  ACCEPT  - if every locked attribute is met, every mutable attribute is
            within its bounds, and price <= {schema.max_price}
  COUNTER - propose attribute values (WITHIN BOUNDS) and/or a new price
  REJECT  - only if no value inside the bounds could ever work

Rules:
  - locked attributes cannot change: {json.dumps(schema.locked)}
  - mutable bounds: {bounds}
  - maximum price you will pay: {schema.max_price}

Reply with ONLY a JSON object, no other text:
{{"requirement_attrs": {{...}}, "price_offer": <number>,
 "message": "short", "accept": <bool>, "reject": <bool>}}"""

    data = _parse_json(_llm(prompt))
    if data is None:
        return NegotiationOffer(round_num, "buyer_reqmorph",
                                schema.base_attrs_dict(), schema.target_price,
                                False, False, "[parse failure]")

    return NegotiationOffer(
        round_num=round_num,
        from_agent="buyer_reqmorph",
        requirement_attrs=data.get("requirement_attrs", {}),
        price=float(data.get("price_offer") or schema.target_price),
        accepted=bool(data.get("accept", False)),
        rejected=bool(data.get("reject", False)),
        message=str(data.get("message", ""))[:200],
    )


# ── Buyer agent: baseline ──────────────────────────────────────────────────

def buyer_agent_baseline(
    schema: RequirementSchema,
    supplier_offer: Optional[NegotiationOffer],
    round_num: int,
    history: List[str],
) -> NegotiationOffer:
    """Buyer whose specification is FIXED. Only price is negotiable."""

    fixed = schema.base_attrs_dict()
    hist = "\n".join(history[-6:]) if history else "No prior rounds."

    if supplier_offer is None:
        prompt = f"""You are a BUYER procurement agent using a PRICE-ONLY protocol.
The specification is FIXED and cannot change for any reason.

Fixed specification: {json.dumps(fixed)}
Quantity: {schema.quantity}
Target price: {schema.target_price}  |  Maximum: {schema.max_price}

Round 1. Send your opening offer.

Reply with ONLY a JSON object:
{{"requirement_attrs": {json.dumps(fixed)}, "price_offer": {schema.target_price},
 "message": "short", "accept": false, "reject": false}}"""
    else:
        prompt = f"""You are a BUYER procurement agent using a PRICE-ONLY protocol.
The specification is FIXED. You cannot relax it under any circumstances.

Fixed specification: {json.dumps(fixed)}
Maximum price: {schema.max_price}

History:
{hist}

Supplier offered: {json.dumps(supplier_offer.requirement_attrs)} at {supplier_offer.price}

Decide:
  - If the supplier's attributes do NOT exactly match the fixed specification,
    you MUST REJECT. There is no mechanism to relax the spec in this protocol.
  - If they match but price > {schema.max_price}, counter on price only.
  - If they match and price <= {schema.max_price}, ACCEPT.

Reply with ONLY a JSON object:
{{"requirement_attrs": {json.dumps(fixed)}, "price_offer": <number>,
 "message": "short", "accept": <bool>, "reject": <bool>}}"""

    data = _parse_json(_llm(prompt))
    if data is None:
        return NegotiationOffer(round_num, "buyer_baseline", fixed,
                                schema.target_price, False, False,
                                "[parse failure]")

    return NegotiationOffer(
        round_num=round_num,
        from_agent="buyer_baseline",
        requirement_attrs=fixed,          # always the fixed spec
        price=float(data.get("price_offer") or schema.target_price),
        accepted=bool(data.get("accept", False)),
        rejected=bool(data.get("reject", False)),
        message=str(data.get("message", ""))[:200],
    )


# ── Supplier agent ─────────────────────────────────────────────────────────

def supplier_agent(
    envelope: CapabilityEnvelope,
    buyer_offer: NegotiationOffer,
    round_num: int,
    history: List[str],
) -> NegotiationOffer:
    """Supplier responding strictly within its capability envelope."""

    hist = "\n".join(history[-6:]) if history else "No prior rounds."
    caps = json.dumps({k: list(v) for k, v in envelope.capabilities.items()})

    prompt = f"""You are a SUPPLIER agent. You can only deliver within your
capability ranges. Never claim a capability you do not have.

{envelope.capability_str()}

History:
{hist}

Buyer's offer (round {round_num}):
  required attributes: {json.dumps(buyer_offer.requirement_attrs)}
  price offered: {buyer_offer.price}
  message: "{buyer_offer.message}"

Decide:
  - If you can meet EVERY required attribute AND price >= {envelope.min_price}: ACCEPT
  - If you cannot meet some attribute, counter with the closest value you CAN
    deliver inside your ranges
  - If the price is below your minimum, counter with a higher price
  - REJECT only if no combination inside your ranges could ever satisfy the buyer

Your capability ranges: {caps}
Your minimum acceptable price: {envelope.min_price}

Reply with ONLY a JSON object:
{{"requirement_attrs": {{...}}, "price": <number>,
 "message": "short", "accept": <bool>, "reject": <bool>}}"""

    data = _parse_json(_llm(prompt))
    if data is None:
        mid = {k: round((lo + hi) / 2, 2)
               for k, (lo, hi) in envelope.capabilities.items()}
        return NegotiationOffer(round_num, "supplier", mid,
                                envelope.min_price, False, False,
                                "[parse failure]")

    return NegotiationOffer(
        round_num=round_num,
        from_agent="supplier",
        requirement_attrs=data.get("requirement_attrs", {}),
        price=float(data.get("price") or envelope.min_price),
        accepted=bool(data.get("accept", False)),
        rejected=bool(data.get("reject", False)),
        message=str(data.get("message", ""))[:200],
    )


# ── Connectivity check ─────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing Gemini connection...")
    try:
        out = _llm('Reply with ONLY this JSON: {"ok": true}')
        print("Raw response:", out)
        parsed = _parse_json(out)
        print("Parsed:", parsed)
        print("\nConnection working." if parsed else "\nConnected, but JSON parsing failed.")
    except Exception as e:
        print("FAILED:", e)
        print("\nCheck: pip install google-genai")
        print("       and that GOOGLE_API_KEY is set in this terminal.")
