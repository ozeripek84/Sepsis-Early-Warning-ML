"""The shipped model: what it refuses, what it says, and how it meets a new hospital."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sepsis_warning import cli, data, features, metrics, models, product, service, split

SMALL = {"settings": {"n_estimators": 20, "num_leaves": 7, "min_child_samples": 20}}


@pytest.fixture(scope="module")
def folder(home, tmp_path_factory):
    with pytest.MonkeyPatch.context() as m:
        m.setattr(models, "tuned", lambda name: SMALL)
        folder = tmp_path_factory.mktemp("model")
        product.save(product.train(home, "A"), folder)
    return folder


@pytest.fixture
def client(folder):
    return TestClient(service.create(folder))


def stay(home, hours: int = 10) -> tuple[pd.DataFrame, dict]:
    some = home[home[data.PATIENT] == home[data.PATIENT].iloc[0]].head(hours)
    rows = some[data.VITALS + data.LABS].astype(object)
    rows = rows.where(rows.notna(), None).to_dict("records")
    for r in rows:  # invented numbers can lie where no living adult is
        r["FiO2"] = r["pH"] = None
    first = some.iloc[0]
    return some.assign(FiO2=np.float32(np.nan), pH=np.float32(np.nan)), {
        "age": float(first["Age"]),
        "male": bool(first["Gender"]),
        "hours_in_hospital_before": -float(first["HospAdmTime"]),
        "hours": rows,
    }


def test_a_saved_model_gives_the_same_scores(home, folder):
    test = split.take(home, "test")
    past = split.take(home, "train")
    again = models.Boosting(**SMALL).fit(features.build(past), past[data.LABEL].to_numpy())
    np.testing.assert_allclose(
        product.load(folder).score(test), again.score(features.build(test)), rtol=1e-6
    )


def test_an_input_from_the_future_stops_the_training(home, monkeypatch):
    monkeypatch.setattr(models, "tuned", lambda name: SMALL)
    honest = features.build

    def leaky(table, kind="values and pattern"):
        next_ = table.groupby(data.PATIENT, sort=False)["Lactate"].bfill()
        return honest(table, kind).assign(next_lactate=next_)

    monkeypatch.setattr(features, "build", leaky)
    with pytest.raises(ValueError, match="next_lactate"):
        product.train(home, "A")


def test_a_visit_sees_that_the_hospital_is_different(home, away, folder):
    ours = product.load(folder)
    calm = product.visit(ours, home)
    other = product.visit(ours, away)
    assert len(other["inputs that differ"]) > len(calm["inputs that differ"])
    assert calm["result"]["auc"] > 0.7
    assert product.visit(ours, away.drop(columns=data.LABEL))["result"] is None


def test_recalibration_repairs_the_probabilities_and_keeps_the_order(away, folder, tmp_path):
    ours, test = product.load(folder), split.take(away, "test")
    new = product.recalibrate(ours, split.take(away, "tune"))
    product.save(new, tmp_path / "new")
    new = product.load(tmp_path / "new")
    y, before, after = test[data.LABEL], ours.score(test), new.score(test)
    assert metrics.log_loss(y, after) < metrics.log_loss(y, before)
    assert metrics.auc(y, after) == pytest.approx(metrics.auc(y, before), abs=1e-6)
    twice = product.recalibrate(new, split.take(away, "tune"))  # not on top of the first one
    assert twice.line == pytest.approx(new.line)


def test_the_service_gives_the_risk_of_the_last_hour(home, folder, client):
    table, body = stay(home)
    r = client.post("/risk", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["risk"] == pytest.approx(float(product.load(folder).score(table)[-1]))
    assert "Not medical advice" in r.json()["note"]


@pytest.mark.parametrize(
    "change",
    [
        {"age": 3},
        {"hours": []},
        {"hours": [{"HR": 900}]},
        {"hours": [{"Heartrate": 80}]},
        {"hours": [{"HR": "fast"}]},
        {"SepsisLabel": 1},
    ],
)
def test_the_service_refuses_what_cannot_be(home, client, change):
    assert client.post("/risk", json=stay(home)[1] | change).status_code == 422


def test_the_service_warns_outside_the_training_range(home, client):
    _, body = stay(home)
    assert client.post("/risk", json=body).json()["outside_training_range"] == []
    body["hours"].append({"Lactate": 60})
    assert client.post("/risk", json=body).json()["outside_training_range"] == ["Lactate"]


def test_the_commands(home, away, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(models, "tuned", lambda name: SMALL)
    monkeypatch.setattr(data, "load", {"A": home, "B": away}.__getitem__)

    def run(*argv):
        argv = [str(a) for a in (*argv, "--model", tmp_path / "m")]
        monkeypatch.setattr(sys, "argv", ["sepsis", *argv])
        cli.main()
        return capsys.readouterr().out

    with pytest.raises(SystemExit, match="Train one first"):
        run("visit")
    assert json.loads(run("train"))["home"] == "A"
    before = json.loads(run("visit"))["result"]
    assert "slope" in run("recalibrate", "--patients", 60)
    assert json.loads(run("visit"))["result"]["auc"] == pytest.approx(before["auc"], abs=1e-4)
    folder = tmp_path / "new"
    folder.mkdir()
    one = away[away[data.PATIENT] == away[data.PATIENT].iloc[0]]
    one.drop(columns=[data.PATIENT, data.HOSPITAL, data.LABEL]).to_csv(
        folder / "p1.psv", sep="|", index=False, na_rep="NaN"
    )
    assert len(run("predict", folder).splitlines()) == len(one) + 1
    run("gate", "--floor", 0.5)
    with pytest.raises(SystemExit, match="worse"):
        run("gate", "--floor", 1.01)
