"""Picks the LLM-backed buyer policy when an API key is available, else the rule-based one."""

from __future__ import annotations

from reqmorph.agents.base import BuyerPolicy
from reqmorph.agents.llm_policy import LLMBuyerPolicy, is_available
from reqmorph.agents.rule_policy import RequirementMutableBuyerPolicy
from reqmorph.guardrail import Guardrail


def make_reqmorph_buyer(max_budget: float, guardrail: Guardrail | None = None, prefer_llm: bool = True) -> BuyerPolicy:
    if prefer_llm and is_available():
        return LLMBuyerPolicy(max_budget=max_budget, guardrail=guardrail)
    return RequirementMutableBuyerPolicy(max_budget=max_budget, guardrail=guardrail)
