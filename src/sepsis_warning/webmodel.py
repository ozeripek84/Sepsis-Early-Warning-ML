"""A small relative of the model that runs in a browser: sixteen inputs that a person can type.

web/model.json holds the cuts and leaves of its trees, the limits of the inputs and, for each
hospital, the correction, the alarm cut and the scores at every half percent of the hours. No row of
a patient is in it. web/model.js computes what `predict` computes here.
"""

import json
import math
from bisect import bisect_right

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import features, metrics, models, split
from .data import LABEL, PATIENT, ROOT

FILE = ROOT / "web" / "model.json"
INPUTS = [
    "Age", "Gender", "HR", "Temp", "Resp", "O2Sat", "SBP", "MAP", "FiO2", "WBC", "Lactate",
    "Creatinine", "BUN", "Bilirubin_total", "Platelets", "Glucose",
]  # fmt: skip
STEPS = 200
SETTINGS = {  # small by choice, not tuned
    "n_estimators": 120, "num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 1000,
    "verbose": -1, "random_state": 0, "n_jobs": models.THREADS,
}  # fmt: skip


def inputs(table: pd.DataFrame) -> np.ndarray:
    """The last known values; a value that was never measured stays missing."""
    return features.values(table)[INPUTS].to_numpy(dtype=float).round(4)


def _flat(node: dict, out: list) -> int:
    """A tree as a list of [input, cut, left, right, where a missing value goes] or [value]."""
    at = len(out)
    out.append(None)
    if "leaf_value" in node:
        out[at] = [round(node["leaf_value"], 5)]
    else:
        left, right = _flat(node["left_child"], out), _flat(node["right_child"], out)
        missing = left if node["default_left"] else right
        out[at] = [node["split_feature"], node["threshold"], left, right, missing]
    return at


def train(home: pd.DataFrame, away: pd.DataFrame) -> dict:
    """Trained in the first hospital; the second one is only used to correct the probabilities."""
    past = split.take(home, "train")
    x = inputs(past)
    booster = lgb.LGBMClassifier(**SETTINGS).fit(x, past[LABEL].to_numpy()).booster_
    trees = []
    for t in booster.dump_model()["tree_info"]:
        nodes: list = []
        _flat(t["tree_structure"], nodes)
        trees.append(nodes)
    limits = {
        c: [round(float(f(x[:, i])), 2) for f in (np.nanmin, np.nanmedian, np.nanmax)]
        for i, c in enumerate(INPUTS)
    }
    model = {"inputs": INPUTS, "limits": limits, "trees": trees, "hospitals": {}}
    for name, table in (("home", home), ("away", away)):
        tune = split.take(table, "tune")
        y, raw = tune[LABEL].to_numpy(), raw_score(model, inputs(tune))
        slope, shift = metrics.line(y, 1 / (1 + np.exp(-raw))) if name == "away" else (1.0, 0.0)
        p = 1 / (1 + np.exp(-(slope * raw + shift)))
        cut = metrics.best_threshold(y, features.positions(tune[PATIENT]), p)
        model["hospitals"][name] = {
            "slope": round(slope, 5),
            "intercept": round(shift, 5),
            "cut": round(cut, 5),
            "ranks": np.quantile(p, np.arange(1, STEPS) / STEPS).round(7).tolist(),
        }
    return model


def raw_score(model: dict, x: np.ndarray) -> np.ndarray:
    """The sum of the leaves for many hours at once."""
    total = np.zeros(len(x))
    for nodes in model["trees"]:
        at = np.zeros(len(x), dtype=int)
        inner = np.array([len(n) > 1 for n in nodes])
        f, cut, left, right, missing = (
            np.array([n[i] if len(n) > 1 else 0 for n in nodes]) for i in range(5)
        )
        leaf = np.array([n[0] if len(n) == 1 else 0.0 for n in nodes])
        while (go := inner[at]).any():
            v = x[np.arange(len(x)), f[at]]
            step = np.where(np.isnan(v), missing[at], np.where(v <= cut[at], left[at], right[at]))
            at = np.where(go, step, at)
        total += leaf[at]
    return total


def score(model: dict, x: np.ndarray, hospital: str = "home") -> np.ndarray:
    h = model["hospitals"][hospital]
    return 1 / (1 + np.exp(-(h["slope"] * raw_score(model, x) + h["intercept"])))


def predict(model: dict, one: dict, hospital: str = "home") -> dict:
    """one: every name in model["inputs"]; None for a value that was never measured."""
    h, total = model["hospitals"][hospital], 0.0
    row = [one[c] for c in model["inputs"]]
    for nodes in model["trees"]:
        n = nodes[0]
        while len(n) > 1:
            v = row[n[0]]
            n = nodes[n[4] if v is None else n[2] if v <= n[1] else n[3]]
        total += n[0]
    p = 1 / (1 + math.exp(-(h["slope"] * total + h["intercept"])))
    return {
        "risk": p,
        "top_share": 1 - bisect_right(h["ranks"], p) / STEPS,
        "alarm": p >= h["cut"],
    }


def save(model: dict) -> None:
    FILE.write_text(json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n")


def load() -> dict:
    return json.loads(FILE.read_text())
