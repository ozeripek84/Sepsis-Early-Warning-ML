"""Every kind of job of the experiment, end to end, on invented stays."""

import json
import sys

import measure
import numpy as np
import pandas as pd
import pytest
import run

from sepsis_warning import data, features, metrics, models, split

SMALL = {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 20}


@pytest.fixture(autouse=True)
def small(monkeypatch, home, away, tmp_path):
    settings = {"boosting": {"settings": SMALL}, "logistic": {"alpha": 10.0}}
    monkeypatch.setattr(models, "tuned", lambda name: settings[name.split()[0]])
    monkeypatch.setattr(run, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(data, "load", {"A": home, "B": away}.__getitem__)


@pytest.mark.parametrize("name", [n for n in run.jobs(False) if n.endswith("|0")])
def test_every_hour_of_the_test_gets_one_score(name, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run", "--only", name])
    run.main()
    (file,) = run.CACHE.glob("*.parquet")
    score, table = pd.read_parquet(file)["score"], run.everyone()
    assert json.loads(file.with_suffix(".json").read_text())["job"] == name
    want = table["part"] != "train"
    if name.startswith("split by hour"):
        want = (table["part"] == "test") & (table[data.HOSPITAL] == name[-3])
    assert list(score.index) == list(table.index[want]) and score.notna().all()
    found = metrics.auc(table.loc[score.index, data.LABEL], score)
    if name.startswith("labels shuffled"):
        assert 0.3 < found < 0.65
    elif name.startswith(("boosting", "looks", "values", "both", "made-up", "split")):
        assert found > 0.7


def test_shares_are_complete_and_do_not_overlap():
    names = list(run.jobs(False))
    assert sorted(n for k in range(6) for n in names[k::6]) == sorted(names)


def test_a_patient_is_in_one_part_only(home, away):
    table = pd.concat([home, away])
    parts = pd.Series(split.part(table[data.PATIENT]), index=table[data.PATIENT])
    assert parts.groupby(level=0).nunique().max() == 1
    share = parts.groupby(level=0).first().value_counts(normalize=True)
    assert abs(share["train"] - 0.6) < 0.08 and abs(share["test"] - 0.2) < 0.08
    again = split.part(table[data.PATIENT].iloc[::-1])[::-1]
    assert (again == parts.to_numpy()).all()  # the order of the rows does not matter


def test_the_mistake_on_purpose_is_caught(home):
    with pytest.raises(ValueError, match="in the next 6 h"):
        features.check_causal(run.ahead, home)
    features.check_causal(run.with_hour, home)


def test_the_network_cannot_look_ahead(home):
    pytest.importorskip("torch")
    model = models.Network(width=8, rounds=1).fit(None, home[data.LABEL], home)
    whole = model.score(None, home)
    at = features.positions(home[data.PATIENT])
    cut = model.score(None, home[at < 10])
    np.testing.assert_allclose(cut, whole[at < 10], atol=1e-6)


def test_a_measurement_the_home_hospital_never_takes_means_nothing(home):
    """Hospital A has no EtCO2 at all; that once turned every input of the network into NaN."""
    home = home.astype(dict.fromkeys(data.VITALS + data.LABS, "float32"))  # as in the files
    here, there = home.assign(EtCO2=np.float32("nan")), home.assign(EtCO2=np.float32(35))
    model = models.Network()
    learned = model._inputs(here)
    assert np.isfinite(learned).all()
    np.testing.assert_array_equal(model._inputs(there), learned)


def test_every_number_of_the_readme_is_measured(monkeypatch, tmp_path):
    """From the jobs to measured.json, with a simple model in the place of the slow ones."""
    monkeypatch.setattr(measure, "RESULTS", tmp_path)
    monkeypatch.setattr(measure, "DRAWS", 10)
    monkeypatch.setattr(measure, "REPAIRS", 5)
    monkeypatch.setattr(measure, "SIZES", (20, 40))
    monkeypatch.setattr(models, "Network", lambda **settings: models.Logistic(100.0))
    monkeypatch.setattr(models, "Foundation", lambda size: models.Logistic(1000.0))
    monkeypatch.setattr(run, "tuned", lambda n, h: models.tuned(n) if n != "network" else {})
    for argv in ([], ["--deep"]):
        monkeypatch.setattr(sys, "argv", ["run", *argv])
        run.main()
    measure.main()
    found = json.loads((tmp_path / "measured.json").read_text())
    rows = found["moving"]["models"]["boosting"]
    gap = found["moving"]["cost of moving"]["boosting"]["B"]["auc"]
    assert gap["difference"] == pytest.approx(
        rows["B on B"]["auc"] - rows["A on B"]["auc"], abs=2e-4
    )
    assert gap["low"] <= gap["difference"] <= gap["high"]
    assert abs(found["controls"]["A"]["looks ahead"]["difference"]) < 1
    assert set(found["repair"]["A on B"]) == {
        "as it came", "a model of this hospital", "20", "40"
    }  # fmt: skip
