"""No input may know the future, and none may come from another patient."""

import numpy as np
import pandas as pd
import pytest

from sepsis_warning import data, features


def two_stays() -> pd.DataFrame:
    nan = np.nan
    table = pd.DataFrame({data.PATIENT: ["a"] * 4 + ["b"] * 3, data.HOUR: [1, 2, 3, 4, 1, 2, 3]})
    for c in data.VITALS + data.LABS + data.ABOUT:
        table[c] = np.float32(nan)
    table["HR"] = [80, nan, 100, 90, nan, 70, nan]
    table["Lactate"] = [2, nan, 5, nan, nan, nan, 1]
    return table


def test_values_by_hand():
    x = features.values(two_stays())
    np.testing.assert_array_equal(x["HR"], [80, 80, 100, 90, np.nan, 70, 70])
    np.testing.assert_array_equal(x["HR mean"], [80, 80, 90, 90, np.nan, 70, 70])
    np.testing.assert_array_equal(x["HR high"], [80, 80, 100, 100, np.nan, 70, 70])
    np.testing.assert_array_equal(x["HR low"], [80, 80, 80, 80, np.nan, 70, 70])
    np.testing.assert_array_equal(x["Lactate"], [2, 2, 5, 5, np.nan, np.nan, 1])
    np.testing.assert_array_equal(x["Lactate change"], [np.nan] * 2 + [3, 3] + [np.nan] * 3)


def test_pattern_by_hand():
    p = features.pattern(two_stays())
    never = features.LONG_AGO
    np.testing.assert_array_equal(p["Lactate hours ago"], [0, 1, 0, 1, never, never, 0])
    np.testing.assert_array_equal(p["kinds of labs in 1 h"], [1, 0, 1, 0, 0, 0, 1])
    np.testing.assert_array_equal(p["kinds of labs in 6 h"], [1, 1, 1, 1, 0, 0, 1])


@pytest.mark.parametrize("kind", features.KINDS)
def test_no_input_knows_the_future(home, kind):
    features.check_causal(lambda t: features.build(t, kind), home)


def test_the_check_catches_an_input_from_the_future(home):
    def leaky(table):
        x = features.build(table)
        later = table.groupby(data.PATIENT, sort=False)[data.LABEL].shift(-6)
        return x.assign(sepsis_in_6_hours=later.fillna(0))

    with pytest.raises(ValueError, match="sepsis_in_6_hours"):
        features.check_causal(leaky, home)


def test_the_check_catches_an_input_filled_backwards(home):
    def leaky(table):
        return table.groupby(data.PATIENT, sort=False)[["Lactate"]].bfill()

    with pytest.raises(ValueError, match="Lactate"):
        features.check_causal(leaky, home)


def test_the_length_of_the_stay_and_the_unit_are_left_out(home):
    x = features.build(home)
    assert not set(features.LEFT_OUT) & set(x) and data.LABEL not in x
    assert {data.HOUR, "Unit1", "Unit2"} == set(features.LEFT_OUT)


def test_filled_gaps_cannot_be_told_from_a_normal_value(home):
    x = features.build(home, "values, gaps filled")
    assert features.fill(x, x.median()).notna().all().all()


def test_mixed_rows_are_refused(home):
    with pytest.raises(ValueError, match="follow each other"):
        features.build(home.sample(frac=1, random_state=0))
