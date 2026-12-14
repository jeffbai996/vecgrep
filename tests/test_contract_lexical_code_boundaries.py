from __future__ import annotations

import pytest

from vecgrep.backend.lexical import EXACT_CODE_BOOST, proximity_boost


@pytest.mark.parametrize(
    "raw_text",
    [
        "failed with err-1234 in worker",
        "saw myerr-12 during startup",
        "code xerr-1299 logged",
    ],
)
def test_proximity_boost_does_not_match_code_substrings(raw_text: str) -> None:
    boost = proximity_boost(
        codes=("err-12",),
        q_tokens=["err-12"],
        q_set={"err-12"},
        doc_tokens=raw_text.split(),
        raw_text_lower=raw_text,
    )
    assert boost == pytest.approx(1.0)


@pytest.mark.parametrize(
    "raw_text",
    [
        "err-12 occurred at start",
        "raised (err-12) during sync",
        "fatal status=err-12",
    ],
)
def test_proximity_boost_matches_bounded_code(raw_text: str) -> None:
    boost = proximity_boost(
        codes=("err-12",),
        q_tokens=["err-12"],
        q_set={"err-12"},
        doc_tokens=["err-12"],
        raw_text_lower=raw_text,
    )
    assert boost == pytest.approx(1.0 + EXACT_CODE_BOOST)
