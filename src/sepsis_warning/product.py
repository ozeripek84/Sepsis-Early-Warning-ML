"""The model that is shipped: LightGBM from one hospital, its cut, and what a new hospital needs to
check it. A folder with `model.txt` and `about.json`; no row of a patient is in them."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import features, metrics, models, split
from .data import LABEL, PATIENT, ROOT

FOLDER = ROOT / "models"
SHIFTED = 0.25  # PSI over which an input counts as different


@dataclass
class Product:
    booster: lgb.Booster
    about: dict
    line: tuple[float, float] = field(default=(1.0, 0.0))  # recalibration for a new hospital

    def __post_init__(self) -> None:
        self.line = tuple(self.about.get("line", (1.0, 0.0)))

    def score(self, table: pd.DataFrame) -> np.ndarray:
        raw = np.asarray(self.booster.predict(features.build(table)[self.about["inputs"]]))
        return metrics.redraw(raw, *self.line)

    def reasons(self, table: pd.DataFrame, top: int = 3) -> list[str]:
        """The inputs that raised the score of the last hour most."""
        x = features.build(table)[self.about["inputs"]].tail(1)
        parts = np.asarray(self.booster.predict(x, pred_contrib=True))[0, :-1]
        return [self.about["inputs"][c] for c in np.argsort(-parts)[:top] if parts[c] > 0]


def groups(x: np.ndarray, bins: int = 10) -> list[float]:
    seen = x[~np.isnan(x)]
    return (
        np.unique(np.quantile(seen, np.linspace(0, 1, bins + 1)[1:-1])).tolist()
        if len(seen)
        else []
    )


def counts(x: np.ndarray, cuts: list[float]) -> np.ndarray:
    """How many values fall into each group; missing values are a group of their own."""
    empty = np.isnan(x)
    inside = np.bincount(np.searchsorted(cuts, x[~empty]), minlength=len(cuts) + 1)
    return np.append(inside, empty.sum())


def psi(before, now) -> float:
    """Population stability index of two rows of counts: under 0.1 calm, over 0.25 a large shift."""
    a, b = (np.maximum(np.asarray(v) / np.sum(v), 1e-4) for v in (before, now))
    return float(((b - a) * np.log(b / a)).sum())


def train(table: pd.DataFrame, home: str, seed: int = 0) -> Product:
    features.check_causal(features.build, table)
    past, tune = split.take(table, "train"), split.take(table, "tune")
    x = features.build(past)
    model = models.Boosting(**models.tuned(f"boosting {home}"))
    booster = model.fit(x, past[LABEL].to_numpy(), seed=seed).model.booster_
    new = features.build(tune)
    score, y = np.asarray(booster.predict(new)), tune[LABEL].to_numpy()
    cuts = {c: groups(new[c].to_numpy()) for c in new}
    about = {
        "home": home,
        "inputs": list(x),
        "patients": int(past[PATIENT].nunique()),
        "hours": len(past),
        "share of hours before sepsis": float(past[LABEL].mean()),
        "cut": metrics.best_threshold(y, features.positions(tune[PATIENT]), score),
        "limits": {c: [round(float(v), 3) for v in (x[c].min(), x[c].max())] for c in x},
        "watch": {
            c: {"cuts": k, "counts": counts(new[c].to_numpy(), k).tolist()} for c, k in cuts.items()
        },
        "scores": {"cuts": (k := groups(score)), "counts": counts(score, k).tolist()},
    }
    return Product(booster, about)


def save(product: Product, folder: Path = FOLDER) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    product.booster.save_model(folder / "model.txt")
    (folder / "about.json").write_text(json.dumps(product.about, indent=1) + "\n")


def load(folder: Path = FOLDER) -> Product:
    if not (folder / "about.json").exists():
        raise SystemExit(f"There is no model in {folder}. Train one first: uv run sepsis train")
    about = json.loads((folder / "about.json").read_text())
    return Product(lgb.Booster(model_file=folder / "model.txt"), about)


def visit(product: Product, table: pd.DataFrame) -> dict:
    """The report of a new hospital (or of a new month at home): does the model still fit?"""
    about, x, score = product.about, features.build(table), product.score(table)
    at = features.positions(table[PATIENT])
    moved = {
        c: round(psi(w["counts"], counts(x[c].to_numpy(), w["cuts"])), 3)
        for c, w in about["watch"].items()
    }
    s = about["scores"]
    rings = metrics.alarms(at, score >= about["cut"])
    out = {
        "patients": int(table[PATIENT].nunique()),
        "alarms per 100 patient days": round(float(rings.sum() / len(at) * 2400), 1),
        "score psi": round(psi(s["counts"], counts(score, s["cuts"])), 3),
        "inputs that differ": {
            c: v for c, v in sorted(moved.items(), key=lambda i: -i[1]) if v > SHIFTED
        },
    }
    if LABEL not in table or not table[LABEL].any():
        return out | {"result": None}  # nothing is known about sepsis yet
    y = table[LABEL].to_numpy()
    slope, intercept = metrics.line(y, score)
    found = metrics.ward(y, at, score >= about["cut"])
    return out | {
        "result": {
            "auc": round(metrics.auc(y, score), 4),
            "utility": round(metrics.utility(y, at, score >= about["cut"]), 4),
            "ece": round(metrics.ece(y, score), 5),
            "slope": round(slope, 3),
            "intercept": round(intercept, 3),
            "caught": found["caught"],
            "with sepsis": found["with sepsis"],
            "false alarms per caught patient": round(found["false alarms per caught patient"], 1),
        }
    }


def recalibrate(product: Product, table: pd.DataFrame) -> Product:
    """New probabilities and a new cut from labelled patients of a new hospital."""
    y, at = table[LABEL].to_numpy(), features.positions(table[PATIENT])
    if not y.any():
        raise SystemExit("None of these patients has sepsis: there is nothing to learn from.")
    plain = Product(product.booster, {k: v for k, v in product.about.items() if k != "line"})
    raw = plain.score(table)
    line = metrics.line(y, raw)
    score = metrics.redraw(raw, *line)
    change = {
        "line": list(line),
        "cut": metrics.best_threshold(y, at, score),
        "scores": {"cuts": (k := groups(score)), "counts": counts(score, k).tolist()},
    }
    return Product(product.booster, plain.about | change)
