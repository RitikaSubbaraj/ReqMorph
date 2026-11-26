"""
reqmorph_groq_agents.py
=======================
LLM agents backed by Groq.

Why Groq rather than Gemini: the Gemini free tier allows only 20 requests
per day on the currently available model, which is far too few (one
scenario alone needs roughly 20 calls). Groq's free tier allows
30 requests/minute and 14,400/day on llama-3.1-8b-instant, which is
ample for a full experiment.

Setup:
    pip install groq
    $env:GROQ_API_KEY="your_key"      (PowerShell)
    export GROQ_API_KEY="your_key"    (Mac/Linux)
Key from https://console.groq.com  (no credit card required)

Exposes exactly the same three functions as the Gemini module, so
run_llm_experiment.py works with either by changing one import.
"""

import json
import os
import re
import time
from typing import List, Optional

from groq import Groq

from reqmorph_schema import (
    CapabilityEnvelope,
    NegotiationOffer,
    RequirementSchema,
)

# llama-3.1-8b-instant : 30 RPM, 14,400 req/day, 500K tokens/day
# llama-3.3-70b-versatile : stronger reasoning but only 1,000 req/day
MODEL = "openai/gpt-oss-120b"

_client = None


def get_client() -> Groq:
    global _client
    if _client is None:
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError(
                "No API key found. Set GROQ_API_KEY in your environment.\n"
                "Get one free at https://console.groq.com"
            )
        _client = Groq(api_key=key)
    return _client


def _llm(prompt: str, max_retries: int = 5) -> str:
    """Call Groq with backoff on rate limits."""
    client = get_client()
    delay = 3.0
    last_err = None

    for _ in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,          # low - we want rule-following
                max_tokens=400,
                response_format={"type": "json_object"},
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if any(t in msg for t in ("429", "rate", "quota", "503",
                                      "unavailable", "timeout", "overload",
                                      "json_validate_failed", "400")):
                time.sleep(delay)
                delay *= 2
                continue
            raise
    raise RuntimeError(f"LLM call failed after {max_retries} retries: {last_err}")


def _parse_json(raw: str) -> Optional[dict]:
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


def _num(value, fallback: float) -> float:
    """Coerce a possibly-null / possibly-string value to float."""
    if value is None:
        return float(fallback)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(fallback)


# ── Buyer agent: ReqMorph ──────────────────────────────────────────────────

def buyer_agent_reqmorph(
    schema: RequirementSchema,
    supplier_offer: Optional[NegotiationOffer],
    round_num: int,
    history: List[str],
) -> NegotiationOffer:
    """Buyer that MAY relax mutable attributes within bounds."""

    bounds = ", ".join(
        f"{k}: [{v.lower_bound}, {v.upper_bound}] (ideal {v.base_value})"
        for k, v in schema.mutable.items()
    )
    hist = "\n".join(history[-6:]) if history else "No prior rounds."

    if supplier_offer is None:
        prompt = f"""You are a BUYER procurement agent. Respond with JSON only.

{schema.base_requirement_str()}

Round 1: send your opening offer at your ideal specification values.

JSON format:
{{"requirement_attrs": {json.dumps(schema.base_attrs_dict())},
 "price_offer": {schema.target_price},
 "message": "short message",
 "accept": false, "reject": false}}"""
    else:
        prompt = f"""You are a BUYER procurement agent. Respond with JSON only.
You MAY relax mutable specification attributes within their bounds if that is
what makes a deal possible.

{schema.base_requirement_str()}

History:
{hist}

Supplier's latest offer:
  attributes: {json.dumps(supplier_offer.requirement_attrs)}
  price: {supplier_offer.price}
  message: "{supplier_offer.message}"

Round {round_num} of 5. Choose one:
  ACCEPT  - set accept=true if every locked attribute is met, every mutable
            attribute is within bounds, and price <= {schema.max_price}
  COUNTER - propose attribute values WITHIN BOUNDS and/or a new price
  REJECT  - set reject=true only if no value inside the bounds could work

Rules:
  locked attributes cannot change: {json.dumps(schema.locked)}
  mutable bounds: {bounds}
  maximum price: {schema.max_price}
  Your target price is {schema.target_price}, but your real limit is {schema.max_price}.
  If the supplier holds firm at any price at or below {schema.max_price} and the
  specification is acceptable, set accept=true. Do not lose a viable deal over
  a price that is within your budget.

JSON format:
{{"requirement_attrs": {{"attr": number}}, "price_offer": number,
 "message": "short", "accept": boolean, "reject": boolean}}"""

    data = _parse_json(_llm(prompt))
    if data is None:
        return NegotiationOffer(round_num, "buyer_reqmorph",
                                schema.base_attrs_dict(), schema.target_price,
                                False, False, "[parse failure]")

    return NegotiationOffer(
        round_num=round_num,
        from_agent="buyer_reqmorph",
        requirement_attrs=data.get("requirement_attrs") or {},
        price=_num(data.get("price_offer"), schema.target_price),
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
    """Buyer whose specification is FIXED. Price-only negotiation."""

    fixed = schema.base_attrs_dict()
    hist = "\n".join(history[-6:]) if history else "No prior rounds."

    if supplier_offer is None:
        prompt = f"""You are a BUYER procurement agent using a PRICE-ONLY protocol.
Respond with JSON only. The specification is FIXED and cannot change.

Fixed specification: {json.dumps(fixed)}
Quantity: {schema.quantity}
Target price: {schema.target_price} | Maximum: {schema.max_price}

Round 1: send your opening offer.

JSON format:
{{"requirement_attrs": {json.dumps(fixed)}, "price_offer": {schema.target_price},
 "message": "short", "accept": false, "reject": false}}"""
    else:
        prompt = f"""You are a BUYER procurement agent using a PRICE-ONLY protocol.
Respond with JSON only. The specification is FIXED - you cannot relax it.

Fixed specification: {json.dumps(fixed)}
Maximum price: {schema.max_price}

History:
{hist}

Supplier offered: {json.dumps(supplier_offer.requirement_attrs)}
at price {supplier_offer.price}
Your target price is {schema.target_price}, but your real limit is {schema.max_price}.
If the supplier holds firm at any price at or below {schema.max_price} and the
specification matches, set accept=true. Do not lose a viable deal over a price
within your budget.
Decide:
  - Compare ONLY these attributes: {json.dumps({k: v for k, v in fixed.items() if k in schema.mutable})}
    Ignore any attribute the supplier does not mention.
  - If the supplier's values for those attributes differ from the fixed spec,
    set reject=true. This protocol has no mechanism to relax the spec.
  - If they match but price > {schema.max_price}, counter on price only.
  - If they match and price <= {schema.max_price}, set accept=true.

JSON format:
{{"requirement_attrs": {json.dumps(fixed)}, "price_offer": number,
 "message": "short", "accept": boolean, "reject": boolean}}"""

    data = _parse_json(_llm(prompt))
    if data is None:
        return NegotiationOffer(round_num, "buyer_baseline", fixed,
                                schema.target_price, False, False,
                                "[parse failure]")

    return NegotiationOffer(
        round_num=round_num,
        from_agent="buyer_baseline",
        requirement_attrs=fixed,            # always the fixed spec
        price=_num(data.get("price_offer"), schema.target_price),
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

    hist = "\n".join(history[-2:]) if history else "No prior rounds."
    caps = json.dumps({k: list(v) for k, v in envelope.capabilities.items()})

    prompt = f"""You are a SUPPLIER agent. Respond with JSON only.
You can only deliver within your capability ranges. Never claim a capability
you do not have.

{envelope.capability_str()}

History:
{hist}

Buyer's offer (round {round_num}):
  required attributes: {json.dumps(buyer_offer.requirement_attrs)}
  price offered: {buyer_offer.price}
  message: "{buyer_offer.message}"

Decide:
  - If you can meet EVERY required attribute AND price >= {envelope.min_price},
    set accept=true
  - If you cannot meet some attribute, counter with the closest value you CAN
    deliver inside your ranges
  - If the price is below your minimum, counter with a higher price
  - Set reject=true only if nothing inside your ranges could satisfy the buyer

Your capability ranges: {caps}
Your minimum acceptable price: {envelope.min_price}

JSON format:
{{"requirement_attrs": {{"attr": number}}, "price": number,
 "message": "short", "accept": boolean, "reject": boolean}}"""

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
        requirement_attrs=data.get("requirement_attrs") or {},
        price=_num(data.get("price"), envelope.min_price),
        accepted=bool(data.get("accept", False)),
        rejected=bool(data.get("reject", False)),
        message=str(data.get("message", ""))[:200],
    )


# ── Connectivity check ─────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Testing Groq connection (model: {MODEL})...")
    try:
        out = _llm('Reply with exactly this JSON and nothing else: {"ok": true}')
        print("Raw response:", out)
        parsed = _parse_json(out)
        print("Parsed:", parsed)
        print("\nConnection working." if parsed
              else "\nConnected, but JSON parsing failed.")
    except Exception as e:
        print("FAILED:", e)
        print("\nCheck:  pip install groq")
        print("        and that GROQ_API_KEY is set in this terminal.")
        print("        Free key: https://console.groq.com")
