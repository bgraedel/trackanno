"""Every clip feature column has a one-line description for the metrics window."""

from __future__ import annotations

import pytest

from trackanno.measure.clipfeatures import context_names, feature_schema
from trackanno.measure.glossary import describe


def test_every_feature_column_is_described() -> None:
    missing = [c for c in (*feature_schema(), *context_names()) if not describe(c, 200)]
    assert not missing, missing


@pytest.mark.parametrize("column,words", [
    ("speed_p90", ("box centre speed", "90th percentile", "px/s")),
    ("immotile_frac", ("below 10 px/s", "share")),
    ("body_rotation_speed", ("Head-Base axis", "rad/s")),
    ("body_turn_abs_mean", ("Head-Base midpoint",)),
    ("ctx_speed_mean", ("200 frames around the clip",)),
    ("ctx_immotile_frac", ("share of the 200 frames around the clip",)),
    ("emb_det_3_delta", ("embedding det", "component 3", "change")),
])
def test_a_description_says_what_the_column_is(column, words) -> None:
    text = describe(column, 200)
    assert all(w in text for w in words), text
    assert text.count("around the clip") <= 1, text


def test_an_unknown_column_has_none() -> None:
    assert describe("clip_id") == "" and describe("nonsense") == ""
