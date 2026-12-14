"""Contract tests: multi-word ASCII aliases match case-insensitively on word boundaries."""
from __future__ import annotations

from vecgrep.backend.aliases import expand_query


def test_multiword_ascii_alias_matches_case_insensitively():
    alias_map = {"relay-service": ["the relay", "rs-1"]}
    expanded, matched = expand_query("Why did The Relay restart last night?", alias_map)
    assert matched == ["relay-service"], f"expected relay-service match, got {matched!r}"
    assert "relay-service" in expanded
    assert "rs-1" in expanded
    # Original form was already present in different case; do not append duplicate "the relay".
    assert expanded.lower().count("the relay") == 1


def test_multiword_ascii_alias_respects_word_boundaries():
    alias_map = {"relay-service": ["the relay", "rs-1"]}
    expanded, matched = expand_query("breathe relaybox latency", alias_map)
    assert matched == [], f"substring inside other words must not match, got {matched!r}"
    assert expanded == "breathe relaybox latency"


def test_cjk_and_single_word_aliases_still_work():
    alias_map = {"alice": ["ali", "小艾"]}
    expanded, matched = expand_query("小艾 mentioned deployment", alias_map)
    assert matched == ["alice"]
    assert "alice" in expanded and "ali" in expanded

    expanded2, matched2 = expand_query("alignment issue", alias_map)
    assert matched2 == []
    assert expanded2 == "alignment issue"
