"""Every clip feature column has a one-line description for the metrics window."""

from __future__ import annotations

import pytest

from trackanno.measure.clipfeatures import context_names, feature_schema
from trackanno.measure.glossary import describe


def test_every_feature_column_is_described() -> None:
    missing = [c for c in (*feature_schema(), *context_names()) if not describe(c, 200)]
    assert not missing, missing


@pytest.mark.parametrize("column,words", [
    ("speed_p90", ("Head-Base midpoint", "box centre", "90th percentile", "px/s")),
    ("present_frac", ("detected", "share")),
    ("body_rotation_speed", ("Head-Base axis", "rad/s")),
    ("path_length", ("path of the cell",)),
    ("ctx_speed_mean", ("200 frames around the clip",)),
    ("ctx_present_frac", ("share of the 200 frames around the clip",)),
    ("emb_det_3_delta", ("embedding det", "component 3", "change")),
])
def test_a_description_says_what_the_column_is(column, words) -> None:
    text = describe(column, 200)
    assert all(w in text for w in words), text
    assert text.count("around the clip") <= 1, text


def test_an_unknown_column_has_none() -> None:
    assert describe("clip_id") == "" and describe("nonsense") == ""
