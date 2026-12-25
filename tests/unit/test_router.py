"""Unit tests for S21 pure rule-based router, YAML config loading, and override rules."""

from pathlib import Path

import pytest

from app.core.config import (
    AliasConfig,
    CandidateConfig,
    CodeRuleConfig,
    ModelsConfig,
    ReasoningRuleConfig,
    RoutingConfig,
    RoutingThresholdsConfig,
    load_models_config,
    load_routing_config,
)
from app.core.errors import BadRequestError
from app.pipeline.router import resolve_route, select_tier_by_rules


def _default_routing_cfg() -> RoutingConfig:
    return load_routing_config(Path("config/routing.yaml"))


def _default_models_cfg() -> ModelsConfig:
    return load_models_config(Path("config/models.yaml"))


def test_load_routing_config_reads_yaml_thresholds_and_keywords() -> None:
    cfg = _default_routing_cfg()
    assert cfg.default_tier == "cheap"
    assert cfg.thresholds.prompt_tokens_gt == 500
    assert cfg.thresholds.turns_gt == 6
    assert cfg.code.fences == ["```"]
    assert cfg.code.keywords == ["def", "class", "SELECT", "function"]
    assert cfg.reasoning.keywords == ["prove", "step by step", "analyze", "compare", "derive"]


def test_rules_drive_decisions_from_config_not_hardcoded_constants() -> None:
    custom = RoutingConfig(
        default_tier="cheap",
        thresholds=RoutingThresholdsConfig(prompt_tokens_gt=10, turns_gt=1),
        code=CodeRuleConfig(fences=["~~~"], keywords=["fn_custom"]),
        reasoning=ReasoningRuleConfig(keywords=["hypothesize"]),
    )
    # Standard config keywords do NOT trigger when excluded from custom config
    dec_plain = select_tier_by_rules(
        [{"role": "user", "content": "def prove analyze ```python"}],
        estimated_prompt_tokens=10,
        routing_config=custom,
    )
    assert (dec_plain.tier, dec_plain.reason) == ("cheap", "default")

    assert (
        select_tier_by_rules(
            [{"role": "user", "content": "hi"}],
            estimated_prompt_tokens=11,
            routing_config=custom,
        ).reason
        == "tokens"
    )
    assert (
        select_tier_by_rules(
            [{"role": "user", "content": "~~~sql"}],
            estimated_prompt_tokens=5,
            routing_config=custom,
        ).reason
        == "code"
    )
    assert (
        select_tier_by_rules(
            [{"role": "user", "content": "use fn_custom here"}],
            estimated_prompt_tokens=5,
            routing_config=custom,
        ).reason
        == "code"
    )
    assert (
        select_tier_by_rules(
            [{"role": "user", "content": "Hypothesize why"}],
            estimated_prompt_tokens=5,
            routing_config=custom,
        ).reason
        == "reasoning"
    )
    assert (
        select_tier_by_rules(
            [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"}],
            estimated_prompt_tokens=5,
            routing_config=custom,
        ).reason
        == "turns"
    )


def test_every_routing_rule_and_boundary() -> None:
    cfg = _default_routing_cfg()

    # 1. Tokens threshold (> 500 -> tokens, == 500 -> default)
    at_limit = select_tier_by_rules(
        [{"role": "user", "content": "hello"}],
        estimated_prompt_tokens=500,
        routing_config=cfg,
    )
    assert (at_limit.tier, at_limit.reason) == ("cheap", "default")
    above_limit = select_tier_by_rules(
        [{"role": "user", "content": "hello"}],
        estimated_prompt_tokens=501,
        routing_config=cfg,
    )
    assert (above_limit.tier, above_limit.reason) == ("strong", "tokens")

    # 2. Code fences and every configured code keyword + non-substring guards
    for prompt in (
        "Check this:\n```python\nx = 1\n```",
        "Write def fib(n):",
        "Implement class UserService:",
        "Run SELECT id FROM users",
        "Declare function greet() {}",
    ):
        dec = select_tier_by_rules(
            [{"role": "user", "content": prompt}],
            estimated_prompt_tokens=15,
            routing_config=cfg,
        )
        assert (dec.tier, dec.reason) == ("strong", "code"), prompt

    # Multimodal content part with code fence
    mm_code = select_tier_by_rules(
        [{"role": "user", "content": [{"type": "text", "text": "```sql\nSELECT 1;\n```"}]}],
        estimated_prompt_tokens=10,
        routing_config=cfg,
    )
    assert (mm_code.tier, mm_code.reason) == ("strong", "code")

    # Non-code English words containing keyword substrings stay cheap
    english_non_code = select_tier_by_rules(
        [
            {
                "role": "user",
                "content": "Please define classification and select a classic functionary",
            }
        ],
        estimated_prompt_tokens=15,
        routing_config=cfg,
    )
    assert (english_non_code.tier, english_non_code.reason) == ("cheap", "default")

    # 3. Every reasoning keyword (case-insensitive & multi-word spacing) + substring guard
    for prompt in (
        "Prove that sqrt(2) is irrational",
        "Solve this step   by step please",
        "Analyze the quarterly figures",
        "Compare Redis vs Postgres",
        "Derive Bayes theorem",
    ):
        dec = select_tier_by_rules(
            [{"role": "user", "content": prompt}],
            estimated_prompt_tokens=15,
            routing_config=cfg,
        )
        assert (dec.tier, dec.reason) == ("strong", "reasoning"), prompt

    english_non_reason = select_tier_by_rules(
        [{"role": "user", "content": "Waiting for manager approval on derivative pricing"}],
        estimated_prompt_tokens=15,
        routing_config=cfg,
    )
    assert (english_non_reason.tier, english_non_reason.reason) == ("cheap", "default")

    # 4. Turns threshold (> 6 non-system turns -> turns; system prompt excluded)
    six_turns = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "1"},
        {"role": "assistant", "content": "2"},
        {"role": "user", "content": "3"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "5"},
        {"role": "assistant", "content": "6"},
    ]
    assert select_tier_by_rules(six_turns, estimated_prompt_tokens=30, routing_config=cfg) == (
        select_tier_by_rules(
            [{"role": "user", "content": "short"}],
            estimated_prompt_tokens=10,
            routing_config=cfg,
        )
    )
    seven_turns = [*six_turns, {"role": "user", "content": "7"}]
    dec_turns = select_tier_by_rules(
        seven_turns, estimated_prompt_tokens=40, routing_config=cfg
    )
    assert (dec_turns.tier, dec_turns.reason) == ("strong", "turns")


def test_rule_evaluation_order_first_match_wins() -> None:
    cfg = _default_routing_cfg()
    many_turns = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"}
        for i in range(8)
    ]

    # Tokens + Code + Reasoning + Turns -> tokens wins
    r_tokens = select_tier_by_rules(
        [*many_turns, {"role": "user", "content": "def f(): # prove and analyze"}],
        estimated_prompt_tokens=501,
        routing_config=cfg,
    )
    assert r_tokens.reason == "tokens"

    # Code + Reasoning + Turns (tokens <= 500) -> code wins
    r_code = select_tier_by_rules(
        [*many_turns, {"role": "user", "content": "def f(): # prove and analyze"}],
        estimated_prompt_tokens=200,
        routing_config=cfg,
    )
    assert r_code.reason == "code"

    # Reasoning + Turns (no code, tokens <= 500) -> reasoning wins
    r_reason = select_tier_by_rules(
        [*many_turns, {"role": "user", "content": "Please analyze and compare"}],
        estimated_prompt_tokens=200,
        routing_config=cfg,
    )
    assert r_reason.reason == "reasoning"

    # Turns only -> turns wins
    r_turns = select_tier_by_rules(
        many_turns,
        estimated_prompt_tokens=200,
        routing_config=cfg,
    )
    assert r_turns.reason == "turns"


def test_resolve_route_override_validation_and_alias_mapping() -> None:
    models_cfg = _default_models_cfg()
    routing_cfg = _default_routing_cfg()

    res_auto_cheap = resolve_route(
        requested_model="auto",
        route_override=None,
        messages=[{"role": "user", "content": "hi"}],
        estimated_prompt_tokens=5,
        models_config=models_cfg,
        routing_config=routing_cfg,
    )
    assert res_auto_cheap.routed_alias == "fast"
    assert res_auto_cheap.tier == "cheap"
    assert res_auto_cheap.reason == "default"
    assert res_auto_cheap.routed_by_router is True
    assert res_auto_cheap.candidates[0].model == "mock-small"

    res_override_strong = resolve_route(
        requested_model="auto",
        route_override="strong",
        messages=[{"role": "user", "content": "hi"}],
        estimated_prompt_tokens=5,
        models_config=models_cfg,
        routing_config=routing_cfg,
    )
    assert res_override_strong.routed_alias == "strong"
    assert res_override_strong.tier == "strong"
    assert res_override_strong.reason == "override"
    assert res_override_strong.routed_by_router is True
    assert res_override_strong.candidates[0].model == "mock-large"

    res_override_fast = resolve_route(
        requested_model="auto",
        route_override="fast",
        messages=[{"role": "user", "content": "SELECT * FROM t"}],
        estimated_prompt_tokens=600,
        models_config=models_cfg,
        routing_config=routing_cfg,
    )
    assert res_override_fast.routed_alias == "fast"
    assert res_override_fast.tier == "cheap"
    assert res_override_fast.reason == "override"
    assert res_override_fast.routed_by_router is True

    # Unknown override value or provider model ID (not a models.yaml alias) -> 400
    for invalid_header in ("", "unknown-alias", "mock-large", "cheap"):
        with pytest.raises(BadRequestError) as exc_info:
            resolve_route(
                requested_model="auto",
                route_override=invalid_header,
                messages=[{"role": "user", "content": "hi"}],
                estimated_prompt_tokens=5,
                models_config=models_cfg,
                routing_config=routing_cfg,
            )
        assert exc_info.value.status_code == 400

    # Custom models.yaml ensures unknown routed tiers fail cleanly
    broken_models = ModelsConfig(
        aliases={
            "broken": AliasConfig(
                router="rules",
                tiers={"cheap": "missing-target", "strong": "strong"},
            ),
            "strong": AliasConfig(
                candidates=[CandidateConfig(provider="mock", model="mock-large")]
            ),
        }
    )
    with pytest.raises(BadRequestError):
        resolve_route(
            requested_model="broken",
            route_override=None,
            messages=[{"role": "user", "content": "hi"}],
            estimated_prompt_tokens=5,
            models_config=broken_models,
            routing_config=routing_cfg,
        )
