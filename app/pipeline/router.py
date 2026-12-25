"""Pure rule-based request router and alias override resolution (S21)."""

import re
from dataclasses import dataclass
from typing import Any

from app.core.config import CandidateConfig, ModelsConfig, RoutingConfig
from app.core.errors import BadRequestError

ROUTE_REASONS = frozenset({"tokens", "code", "reasoning", "turns", "default", "override"})


@dataclass(frozen=True, slots=True)
class RuleDecision:
    """Tier and bounded reason selected by pure rule evaluation."""

    tier: str
    reason: str


@dataclass(frozen=True, slots=True)
class RouteResolution:
    """Resolved candidate chain, effective tier/alias, and bounded routing reason."""

    routed_alias: str
    candidates: list[CandidateConfig]
    tier: str
    reason: str
    routed_by_router: bool


def _extract_message_texts(messages: list[dict[str, Any]]) -> list[str]:
    """Extract string and multimodal text segments across chat messages."""
    texts: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
    return texts


def _count_conversation_turns(messages: list[dict[str, Any]]) -> int:
    """Count non-system/developer turns across the message list."""
    return sum(
        1
        for msg in messages
        if str(msg.get("role") or "").strip().lower() not in {"system", "developer"}
    )


def _compile_keyword_pattern(
    keywords: list[str], *, case_sensitive: bool
) -> re.Pattern[str] | None:
    parts: list[str] = []
    for kw in keywords:
        cleaned = kw.strip()
        if not cleaned:
            continue
        tokens = [re.escape(tok) for tok in cleaned.split()]
        body = r"\s+".join(tokens)
        parts.append(rf"(?<!\w){body}(?!\w)")
    if not parts:
        return None
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile("|".join(parts), flags)


def select_tier_by_rules(
    messages: list[dict[str, Any]],
    *,
    estimated_prompt_tokens: int,
    routing_config: RoutingConfig,
) -> RuleDecision:
    """Pure ordered router evaluating tokens -> code -> reasoning -> turns -> default."""
    if estimated_prompt_tokens > routing_config.thresholds.prompt_tokens_gt:
        return RuleDecision(tier="strong", reason="tokens")

    texts = _extract_message_texts(messages)
    combined_text = "\n".join(texts)

    fences = [f for f in routing_config.code.fences if f]
    if any(fence in combined_text for fence in fences):
        return RuleDecision(tier="strong", reason="code")

    code_pattern = _compile_keyword_pattern(
        routing_config.code.keywords, case_sensitive=True
    )
    if code_pattern is not None and code_pattern.search(combined_text):
        return RuleDecision(tier="strong", reason="code")

    reasoning_pattern = _compile_keyword_pattern(
        routing_config.reasoning.keywords, case_sensitive=False
    )
    if reasoning_pattern is not None and reasoning_pattern.search(combined_text):
        return RuleDecision(tier="strong", reason="reasoning")

    if _count_conversation_turns(messages) > routing_config.thresholds.turns_gt:
        return RuleDecision(tier="strong", reason="turns")

    return RuleDecision(tier=routing_config.default_tier, reason="default")


def _tier_for_alias(alias_name: str, models_config: ModelsConfig) -> str:
    """Map a resolved candidate alias back to its tier label (`cheap`, `strong`, etc.)."""
    for alias in models_config.aliases.values():
        if alias.tiers:
            for tier_name, target_alias in alias.tiers.items():
                if target_alias == alias_name:
                    return tier_name
    return alias_name


def resolve_route(
    *,
    requested_model: str,
    route_override: str | None,
    messages: list[dict[str, Any]],
    estimated_prompt_tokens: int,
    models_config: ModelsConfig,
    routing_config: RoutingConfig,
) -> RouteResolution:
    """Resolve `model` + optional `X-GW-Route` header into candidates, tier, and reason."""
    requested_alias = models_config.get_alias(requested_model)
    if requested_alias is None:
        raise BadRequestError(
            f"Unknown model alias '{requested_model}'",
            code="model_not_found",
            param="model",
        )

    if route_override is not None:
        override_name = route_override.strip()
        override_alias = models_config.get_alias(override_name) if override_name else None
        if override_alias is None:
            raise BadRequestError(
                "Unknown X-GW-Route model alias",
                code="invalid_route",
                param="X-GW-Route",
            )
        if override_alias.candidates:
            return RouteResolution(
                routed_alias=override_name,
                candidates=list(override_alias.candidates),
                tier=_tier_for_alias(override_name, models_config),
                reason="override",
                routed_by_router=True,
            )
        decision = select_tier_by_rules(
            messages,
            estimated_prompt_tokens=estimated_prompt_tokens,
            routing_config=routing_config,
        )
        target_name = override_alias.tiers.get(decision.tier) or override_alias.tiers.get(
            routing_config.default_tier
        )
        if not target_name:
            target_name = next(iter(override_alias.tiers.values()))
        target_cfg = models_config.get_alias(target_name)
        if target_cfg is None or not target_cfg.candidates:
            raise BadRequestError(
                f"Alias '{override_name}' tier '{target_name}' has no candidates",
                code="invalid_model_config",
                param="X-GW-Route",
            )
        return RouteResolution(
            routed_alias=target_name,
            candidates=list(target_cfg.candidates),
            tier=decision.tier,
            reason="override",
            routed_by_router=True,
        )

    if requested_alias.candidates:
        return RouteResolution(
            routed_alias=requested_model,
            candidates=list(requested_alias.candidates),
            tier=_tier_for_alias(requested_model, models_config),
            reason="default",
            routed_by_router=False,
        )

    decision = select_tier_by_rules(
        messages,
        estimated_prompt_tokens=estimated_prompt_tokens,
        routing_config=routing_config,
    )
    target_alias_name = (
        requested_alias.tiers.get(decision.tier)
        or requested_alias.tiers.get(routing_config.default_tier)
        or next(iter(requested_alias.tiers.values()))
    )
    target_alias = models_config.get_alias(target_alias_name)
    if target_alias is None or not target_alias.candidates:
        raise BadRequestError(
            f"Alias '{requested_model}' tier '{target_alias_name}' has no candidates",
            code="invalid_model_config",
            param="model",
        )
    return RouteResolution(
        routed_alias=target_alias_name,
        candidates=list(target_alias.candidates),
        tier=decision.tier,
        reason=decision.reason,
        routed_by_router=True,
    )
