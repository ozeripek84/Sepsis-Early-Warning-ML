"""The ladder: rules from the bedside, tuned classics, new methods. All have fit and score.

fit(x, y, table) gets the hours of the training patients; score(x, table) gives one number for each
hour. `table` is the raw record, for the rules and for the network, which read it themselves.
"""

import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from .data import LABS, PATIENT, VITALS
from .features import STATIC, fill, last_known, positions

TUNED = Path(__file__).with_name("tuned.json")  # written by evals/tune.py
THREADS = int(os.getenv("THREADS", "2"))


def tuned(name: str) -> dict:
    return json.loads(TUNED.read_text())[name]["settings"]


class Sirs:
    """Systemic inflammatory response: how many of the four signs are there now (0 to 4)?"""

    def fit(self, x, y, table=None, seed: int = 0) -> "Sirs":
        return self

    def score(self, x: pd.DataFrame, table=None) -> np.ndarray:
        signs = [
            (x["Temp"] > 38) | (x["Temp"] < 36),
            x["HR"] > 90,
            (x["Resp"] > 20) | (x["PaCO2"] < 32),
            (x["WBC"] > 12) | (x["WBC"] < 4),
        ]
        return sum(s.astype(float) for s in signs).to_numpy()


class Qsofa:
    """Quick SOFA without the mental state, which the data does not have (0 to 2, not 3)."""

    def fit(self, x, y, table=None, seed: int = 0) -> "Qsofa":
        return self

    def score(self, x: pd.DataFrame, table=None) -> np.ndarray:
        return ((x["Resp"] >= 22).astype(float) + (x["SBP"] <= 100)).to_numpy()


class Logistic:
    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = alpha

    def fit(self, x, y, table=None, seed: int = 0) -> "Logistic":
        self.medians = x.median()
        self.model = make_pipeline(
            QuantileTransformer(output_distribution="normal", random_state=seed),
            LogisticRegression(alpha=self.alpha, max_iter=500),
        ).fit(fill(x, self.medians), y)
        return self

    def score(self, x, table=None) -> np.ndarray:
        return self.model.predict_proba(fill(x, self.medians))[:, 1]


class Boosting:
    """LightGBM. filled: a value that was never measured becomes the median of the training data."""

    def __init__(self, settings: dict, filled: bool = False, threads: int = THREADS) -> None:
        self.settings, self.filled, self.threads = settings, filled, threads

    def fit(self, x, y, table=None, seed: int = 0) -> "Boosting":
        if self.filled:
            self.medians = x.median()
            x = fill(x, self.medians)
        self.model = lgb.LGBMClassifier(
            **self.settings, random_state=seed, n_jobs=self.threads, verbose=-1
        ).fit(x, y)
        return self

    def score(self, x, table=None) -> np.ndarray:
        return self.model.predict_proba(fill(x, self.medians) if self.filled else x)[:, 1]


def sample(y, size: int, seed: int = 0) -> np.ndarray:
    """Hours for a model that cannot read them all: a third before sepsis, at most."""
    y, r = np.asarray(y, dtype=bool), np.random.default_rng(seed)
    yes, no = np.flatnonzero(y), np.flatnonzero(~y)
    yes = r.choice(yes, min(size // 3, len(yes)), replace=False)
    no = r.choice(no, min(size - len(yes), len(no)), replace=False)
    return np.sort(np.r_[yes, no])


def correct(p: np.ndarray, share_then: float, share_now: float) -> np.ndarray:
    """Probabilities for another share of positive hours; their order stays the same."""
    yes = p * share_now / share_then
    no = (1 - p) * (1 - share_now) / (1 - share_then)
    return yes / (yes + no)


class Foundation:
    """TabICLv2 reads a sample of labelled hours as an example and answers; nothing is trained."""

    def __init__(self, size: int, members: int = 4, threads: int = THREADS) -> None:
        self.size, self.members, self.threads = size, members, threads

    def fit(self, x, y, table=None, seed: int = 0) -> "Foundation":
        from tabicl import TabICLClassifier

        rows = sample(y, self.size, seed)
        self.then, self.now = float(np.mean(y[rows])), float(np.mean(y))
        self.model = TabICLClassifier(
            n_estimators=self.members, kv_cache=True, device="cpu", n_jobs=self.threads,
            batch_size=1, random_state=seed,  # one member at a time: 133 inputs fill the memory
        ).fit(x.iloc[rows], y[rows])  # fmt: skip
        return self

    def score(self, x, table=None, chunk: int = 5000) -> np.ndarray:
        parts = [
            self.model.predict_proba(x.iloc[i : i + chunk])[:, 1] for i in range(0, len(x), chunk)
        ]
        return correct(np.concatenate(parts).astype(float), self.then, self.now)


class Network:
    """A small recurrent network (GRU) that reads the stay hour by hour, so it cannot look ahead.
    For each hour: the last values, whether each was measured now, and how long ago it was."""

    def __init__(self, width: int = 64, rounds: int = 8, rate: float = 3e-3, batch: int = 128):
        self.width, self.rounds, self.rate, self.batch = width, rounds, rate, batch

    def _inputs(self, table: pd.DataFrame) -> np.ndarray:
        at = positions(table[PATIENT])
        raw = table[VITALS + LABS].to_numpy(dtype="float32", copy=True)
        if not hasattr(self, "never"):
            self.never = np.isnan(raw).all(axis=0)  # EtCO2 in hospital A: nothing to learn from
        raw[:, self.never] = np.nan  # so the other hospital's values meet no untrained weights
        value, ago = last_known(raw, at)
        still = table[STATIC].to_numpy(dtype="float32")
        x = np.concatenate([value, still], axis=1)
        if not hasattr(self, "middle"):
            x[0, : len(self.never)][self.never] = 0  # a middle for the empty columns
            self.middle = np.nanmedian(x, axis=0)
            self.wide = np.nanstd(x, axis=0) + 1e-6
        x = np.clip((np.where(np.isnan(x), self.middle, x) - self.middle) / self.wide, -5, 5)
        ago = np.exp(-np.where(np.isnan(ago), np.inf, ago) / 12)  # 1 now, 0 never
        return np.concatenate([x, ~np.isnan(raw), ago], axis=1).astype("float32")

    def _stays(self, table) -> list[slice]:
        at = positions(table[PATIENT])
        first = np.flatnonzero(at == 0)
        return [slice(a, b) for a, b in zip(first, np.r_[first[1:], len(at)], strict=True)]

    def fit(self, x, y, table, seed: int = 0) -> "Network":
        import torch
        from torch import nn
        from torch.nn.utils.rnn import pad_sequence

        torch.manual_seed(seed)
        torch.set_num_threads(THREADS)
        inputs, stays = torch.from_numpy(self._inputs(table)), self._stays(table)
        truth = torch.from_numpy(np.asarray(y, dtype="float32"))
        self.reader = nn.GRU(inputs.shape[1], self.width, batch_first=True)
        self.answer = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.width, 1))
        parts = [*self.reader.parameters(), *self.answer.parameters()]
        steps = torch.optim.AdamW(parts, lr=self.rate, weight_decay=1e-2)
        batches = (len(stays) + self.batch - 1) // self.batch
        plan = torch.optim.lr_scheduler.OneCycleLR(steps, self.rate, self.rounds * batches)
        r = np.random.default_rng(seed)
        self.answer.train()
        for _ in range(self.rounds):
            order = r.permutation(len(stays))
            for i in range(0, len(order), self.batch):
                chosen = [stays[k] for k in order[i : i + self.batch]]
                a = pad_sequence([inputs[s] for s in chosen], batch_first=True)
                b = pad_sequence([truth[s] for s in chosen], batch_first=True, padding_value=-1)
                said = self.answer(self.reader(a)[0])[..., 0]
                real = b >= 0
                loss = nn.functional.binary_cross_entropy_with_logits(said[real], b[real])
                steps.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(parts, 1.0)
                steps.step()
                plan.step()
        return self

    def score(self, x, table) -> np.ndarray:
        import torch
        from torch.nn.utils.rnn import pad_sequence

        inputs, stays = torch.from_numpy(self._inputs(table)), self._stays(table)
        out = np.empty(len(table), dtype=float)
        self.answer.eval()
        with torch.no_grad():
            for i in range(0, len(stays), 256):
                some = stays[i : i + 256]
                a = pad_sequence([inputs[s] for s in some], batch_first=True)
                p = torch.sigmoid(self.answer(self.reader(a)[0])[..., 0]).numpy()
                for row, s in zip(p, some, strict=True):
                    out[s] = row[: s.stop - s.start]
        return out
