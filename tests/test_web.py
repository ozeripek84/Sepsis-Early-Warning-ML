"""The model in the browser gives the same numbers as Python."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from sepsis_warning import webmodel
from sepsis_warning.data import ROOT

R = np.random.default_rng(0)


@pytest.fixture(scope="module", params=["invented", "shipped"])
def model(request, home, away, tmp_path_factory):
    if request.param == "shipped":
        if not webmodel.FILE.exists():
            pytest.skip("web/model.json is not there yet")
        return webmodel.load(), webmodel.FILE
    file = tmp_path_factory.mktemp("web") / "model.json"
    ours = webmodel.train(home, away)
    file.write_text(json.dumps(ours))
    return ours, file


def anyone(model: dict) -> dict:
    one = {}
    for c, (low, _, high) in model["limits"].items():
        wide = 0.1 * (high - low)
        one[c] = float(R.uniform(low - wide, high + wide)) if R.random() > 0.2 else None
    return one


def run_js(file, body: str, payload) -> list:
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    code = f"""import * as m from "{(ROOT / "web" / "model.js").as_uri()}";import fs from "fs";
      const model = JSON.parse(fs.readFileSync({json.dumps(str(file))}));
      const input = JSON.parse(fs.readFileSync(0));
      console.log(JSON.stringify(input.map((x) => {body})));"""
    r = subprocess.run(
        ["node", "--input-type=module", "-e", code],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.parametrize("hospital", ["home", "away"])
def test_javascript_and_python_agree(model, hospital):
    ours, file = model
    people = [anyone(ours) for _ in range(300)]
    theirs = run_js(file, f'm.predict(model, x, "{hospital}")', people)
    for mine, other in zip(
        [webmodel.predict(ours, x, hospital) for x in people], theirs, strict=True
    ):
        assert other["risk"] == pytest.approx(mine["risk"], abs=1e-12)
        assert other["top_share"] == pytest.approx(mine["top_share"], abs=1e-12)
        assert other["alarm"] == mine["alarm"]


def test_what_lies_outside_the_training_range_is_named(model):
    ours, file = model
    one = {c: middle for c, (_, middle, _) in ours["limits"].items()}
    odd = one | {"Lactate": ours["limits"]["Lactate"][2] + 1, "HR": None}
    assert run_js(file, "m.outside(model, x)", [one, odd]) == [[], ["Lactate"]]


def test_one_and_many_agree(home, away):
    ours = webmodel.train(home, away)
    x = webmodel.inputs(home.head(60))
    people = [
        dict(zip(webmodel.INPUTS, (None if np.isnan(v) else v for v in r), strict=True)) for r in x
    ]
    for hospital in ("home", "away"):
        each = [webmodel.predict(ours, p, hospital)["risk"] for p in people]
        np.testing.assert_allclose(each, webmodel.score(ours, x, hospital), atol=1e-12)


def test_the_file_holds_no_rows(model):
    ours, _ = model
    assert set(ours) == {"inputs", "limits", "trees", "hospitals"}
    assert set(ours["hospitals"]["away"]) == {"slope", "intercept", "cut", "ranks"}
