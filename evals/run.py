"""Trains every model in each home hospital and scores the tune and test patients of both. Leaves
one score for every hour in cache/ (never in git) and what each run cost.

uv run python evals/run.py --share 1/6
uv run --extra deep python evals/run.py --deep --share 1/6
"""

import argparse
import json
import time

import numpy as np
import pandas as pd

from sepsis_warning import data, features, models, split
from sepsis_warning.data import HOSPITAL, HOUR, LABEL, LABS, PATIENT, VITALS

CACHE = data.ROOT / "cache"
READS = 10_000  # hours that TabICLv2 reads, from evals/pilot.py


def tuned(name: str, home: str) -> dict:
    return models.tuned(f"{name} {home}")


def make(name: str, home: str):
    return {
        "sirs": models.Sirs,
        "qsofa": models.Qsofa,
        "logistic": lambda: models.Logistic(**tuned("logistic", home)),
        "boosting": lambda: models.Boosting(**tuned("boosting", home)),
        "filled": lambda: models.Boosting(**tuned("boosting", home), filled=True),
        "network": lambda: models.Network(**tuned("network", home)),
        "foundation": lambda: models.Foundation(READS),
    }[name]()


def everyone() -> pd.DataFrame:
    """Both hospitals, with the part of each patient."""
    table = pd.concat([data.load(h) for h in "AB"], ignore_index=True)
    return table.assign(part=split.part(table[PATIENT]))


def ahead(table: pd.DataFrame) -> pd.DataFrame:
    """The mistake on purpose: gaps filled backwards, and the mean of the next six hours."""
    stays = table.groupby(PATIENT, sort=False)
    labs = stays[LABS].bfill().add_suffix(" next")
    later = [stays[VITALS].shift(-k) for k in range(1, 7)]
    vitals = pd.DataFrame(
        np.nanmean(np.stack([v.to_numpy(dtype="float32") for v in later]), axis=0),
        columns=[f"{c} in the next 6 h" for c in VITALS], index=table.index,
    )  # fmt: skip
    return pd.concat([features.build(table), labs, vitals], axis=1).astype("float32")


def hour_alone(table: pd.DataFrame) -> pd.DataFrame:
    return table[[HOUR]].astype("float32")


def with_hour(table: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([features.build(table), hour_alone(table)], axis=1)


def kind(name: str):
    return lambda table: features.build(table, name)


INPUTS = {  # job: (model, inputs, seeds)
    "sirs": ("sirs", kind("values, gaps visible"), 1),
    "qsofa": ("qsofa", kind("values, gaps visible"), 1),
    "logistic": ("logistic", features.build, 1),
    "boosting": ("boosting", features.build, 5),
    "values, gaps visible": ("boosting", kind("values, gaps visible"), 3),
    "values, gaps filled": ("filled", kind("values, gaps filled"), 3),
    "pattern only": ("boosting", kind("pattern only"), 3),
    "looks ahead": ("boosting", ahead, 1),
    "hour alone": ("boosting", hour_alone, 1),
    "with the hour": ("boosting", with_hour, 3),
}
DEEP = {"network": ("network", features.build, 3), "foundation": ("foundation", features.build, 1)}


def play(table, name: str, home: str, seed: int, change=None, train=None) -> tuple:
    """change(y) may damage the labels; train: other rows than the train patients of the home."""
    model, inputs, _ = (INPUTS | DEEP).get(name, INPUTS["boosting"])
    if train is None:
        train = (table["part"] == "train") & (table[HOSPITAL].isin(list(home)))
    past = table[train]
    y = past[LABEL].to_numpy()
    y = change(y) if change else y
    x = inputs(past)
    start = time.perf_counter()
    m = make(model, home[0]).fit(x, y, past, seed=seed)
    fit = time.perf_counter() - start
    del x
    rest = table[table["part"] != "train"]
    x = inputs(rest)
    start = time.perf_counter()
    score = pd.Series(m.score(x, rest), index=rest.index)
    end = time.perf_counter() - start
    note = {"trained on": len(past), "fit": round(fit, 2), "score": round(end, 2)}
    return score, note | {"scored": len(rest), "inputs": x.shape[1]}


def made_up(table: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Every patient goes to one of two hospitals that do not exist."""
    names = table[PATIENT].unique()
    coin = dict(zip(names, np.random.default_rng(seed).choice(["A", "B"], len(names)), strict=True))
    return table.assign(**{HOSPITAL: table[PATIENT].map(coin)})


def by_hour(table: pd.DataFrame, home: str, seed: int) -> tuple:
    """The mistake: hours divided at random, so that a patient is on both sides. Half of the hours
    of the test patients are learned, the other half is scored; as many hours in training."""
    r = np.random.default_rng(seed)
    ours = table[HOSPITAL] == home
    test = (table["part"] == "test") & ours
    out = []
    size = int((ours & (table["part"] == "train")).sum())
    half = pd.Series(r.random(len(table)) < 0.5, index=table.index)
    for side in (half, ~half):
        judged = test & side
        pool = np.flatnonzero(ours & ~judged)
        train = np.zeros(len(table), dtype=bool)
        train[r.choice(pool, size, replace=False)] = True
        x = features.build(table[ours])
        m = make("boosting", home).fit(x[train[ours]], table[LABEL][train].to_numpy(), seed=seed)
        out.append(pd.Series(m.score(x[judged[ours]]), index=table.index[judged]))
    return pd.concat(out).sort_index(), {"trained on": size}


def jobs(deep: bool) -> dict:
    out = {}
    for name, (_, _, seeds) in (DEEP if deep else INPUTS).items():
        for home in "AB":
            for seed in range(seeds):
                out[f"{name}|{home}|{seed}"] = lambda t, n=name, h=home, s=seed: play(t, n, h, s)
    if deep:
        return out
    for seed in range(3):
        out[f"both hospitals|AB|{seed}"] = lambda t, s=seed: play(t, "boosting", "AB", s)
        for home in "AB":
            out[f"made-up hospitals|{home}|{seed}"] = lambda t, h=home, s=seed: play(
                made_up(t, 7), "boosting", h, s
            )
            out[f"split by hour|{home}|{seed}"] = lambda t, h=home, s=seed: by_hour(t, h, s)
    for home in "AB":
        out[f"labels shuffled|{home}|0"] = lambda t, h=home: play(
            t, "boosting", h, 0, change=np.random.default_rng(5).permutation
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", default="1/1")
    parser.add_argument("--deep", action="store_true", help="the network and the foundation model")
    parser.add_argument("--only", default="", help="run only the jobs whose name begins like this")
    args = parser.parse_args()
    part, parts = map(int, args.share.split("/"))
    CACHE.mkdir(exist_ok=True)
    table = everyone()
    todo = [(n, f) for n, f in jobs(args.deep).items() if n.startswith(args.only)]
    for number, (name, run) in enumerate(todo):
        file = CACHE / f"{name.replace('|', '_').replace(' ', '-')}.parquet"
        if number % parts != part - 1 or file.exists():
            continue
        start = time.perf_counter()
        score, note = run(table)
        score.astype("float32").rename("score").rename_axis("row").to_frame().to_parquet(file)
        file.with_suffix(".json").write_text(json.dumps({"job": name} | note))
        print(name, len(score), round(time.perf_counter() - start), "s", flush=True)


if __name__ == "__main__":
    main()
