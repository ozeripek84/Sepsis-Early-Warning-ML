"""From the scores in cache/ to every number in the README: evals/results/measured.json.

uv run python evals/measure.py

Needs the data and the scores of evals/run.py. The file it writes holds only sums over many
patients.
"""

import json
import statistics
import warnings
from functools import cache

import numpy as np
import pandas as pd
import run

from sepsis_warning import data, features, metrics
from sepsis_warning.data import HOSPITAL, HOUR, LABEL, PATIENT

RESULTS = data.ROOT / "evals" / "results"
DRAWS, REPAIRS = 1000, 200
SIZES = (50, 100, 200, 500, 1000)
OTHER = {"A": "B", "B": "A"}
THRESHOLDS = (0.01, 0.02, 0.03, 0.05, 0.075, 0.1)
MODELS = ("sirs", "qsofa", "logistic", "boosting", "network", "foundation")
RULES = ("sirs", "qsofa")  # they give points, not probabilities


class Group:
    """The hours of one part of one hospital: the truth and who they belong to."""

    def __init__(self, table: pd.DataFrame) -> None:
        self.table = table
        self.y = table[LABEL].to_numpy()
        self.at = features.positions(table[PATIENT])
        self.stay = np.cumsum(self.at == 0) - 1
        self.patients = int(self.stay[-1]) + 1

    def draws(self, n: int = DRAWS, seed: int = 11):
        """How often each hour counts when patients are drawn again."""
        r = np.random.default_rng(seed)
        for _ in range(n):
            times = np.bincount(r.integers(self.patients, size=self.patients), None, self.patients)
            yield times[self.stay].astype(float)


class Lab:
    """Everything that has been scored."""

    def __init__(self, table: pd.DataFrame) -> None:
        self.table = table
        self.groups = {
            (h, p): Group(table[(table[HOSPITAL] == h) & (table["part"] == p)])
            for h in "AB"
            for p in ("tune", "test")
        }

    @cache  # noqa: B019 - one Lab for the whole run
    def file(self, name: str, home: str, seed: int) -> pd.Series:
        path = run.CACHE / f"{name}_{home}_{seed}.parquet".replace(" ", "-")
        return pd.read_parquet(path)["score"].astype(float)

    def note(self, name: str, home: str, seed: int = 0) -> dict:
        path = run.CACHE / f"{name}_{home}_{seed}.json".replace(" ", "-")
        return json.loads(path.read_text())

    def seeds(self, name: str, home: str) -> list[int]:
        files = run.CACHE.glob(f"{name}_{home}_*.parquet".replace(" ", "-"))
        found = sorted(int(f.stem.rsplit("_", 1)[1]) for f in files)
        if not found:
            raise SystemExit(f"cache/ has no scores of {name}, home {home}")
        return found

    def scores(self, name: str, home: str, where: str, part: str = "test") -> list[np.ndarray]:
        rows = self.groups[where, part].table.index
        return [self.file(name, home, s).loc[rows].to_numpy() for s in self.seeds(name, home)]

    def cuts(self, name: str, home: str, where: str | None = None) -> list[float]:
        """The cut with the highest score of the challenge on the tune patients of the home."""
        g = self.groups[where or home, "tune"]
        return [
            metrics.best_threshold(g.y, g.at, s)
            for s in self.scores(name, home, where or home, "tune")
        ]


def mean(values, digits: int = 4) -> float:
    return round(float(statistics.mean(values)), digits)


def interval(point: float, drawn: list[float], digits: int = 4) -> dict:
    low, high = np.percentile(drawn, [2.5, 97.5])
    return {
        "difference": round(float(point), digits),
        "low": round(float(low), digits),
        "high": round(float(high), digits),
    }


def auc_difference(g: Group, ours: list, theirs: list) -> dict:
    """AUROC of ours minus theirs on the same patients; the mean over the seeds of each."""
    a, b = ([metrics.Order(g.y, s) for s in group] for group in (ours, theirs))

    def gap(w=None) -> float:
        return statistics.mean(o.auc(w) for o in a) - statistics.mean(o.auc(w) for o in b)

    return interval(gap(), [gap(w) for w in g.draws()])


def points(g: Group, score: np.ndarray, cut: float) -> tuple:
    """Per patient: the points of the challenge that were won, and the most that can be won."""
    loud, quiet = metrics.worth(g.y, g.at)
    got = np.where(score >= cut, loud, quiet) - quiet
    best = np.maximum(loud, quiet) - quiet
    return (np.bincount(g.stay, v, g.patients) for v in (got, best))


def utility_difference(g: Group, ours: list[tuple], theirs: list[tuple]) -> dict:
    """ours, theirs: (score, cut) for every seed."""
    a, b = ([list(points(g, *o)) for o in group] for group in (ours, theirs))

    def gap(times) -> float:
        return statistics.mean((times * w).sum() / (times * m).sum() for w, m in a) - (
            statistics.mean((times * w).sum() / (times * m).sum() for w, m in b)
        )

    r = np.random.default_rng(11)
    drawn = [
        gap(np.bincount(r.integers(g.patients, size=g.patients), None, g.patients))
        for _ in range(DRAWS)
    ]
    return interval(gap(np.ones(g.patients)), drawn)


def row(lab: Lab, name: str, home: str, where: str) -> dict:
    g = lab.groups[where, "test"]
    scores, cuts = lab.scores(name, home, where), lab.cuts(name, home)
    out = {
        "auc": mean(metrics.auc(g.y, s) for s in scores),
        "average precision": mean(metrics.Order(g.y, s).precision() for s in scores),
        "utility": mean(
            metrics.utility(g.y, g.at, s >= c) for s, c in zip(scores, cuts, strict=True)
        ),
    }
    if name not in RULES:
        lines = [metrics.line(g.y, s) for s in scores]
        out |= {
            "ece": mean((metrics.ece(g.y, s) for s in scores), 5),
            "mean probability": mean((s.mean() for s in scores), 5),
            "slope": mean((a for a, _ in lines), 3),
            "intercept": mean((b for _, b in lines), 3),
        }
    return out


def moving(lab: Lab) -> dict:
    """Every model at home and away; and on the same patients, the local model minus the guest."""
    out = {"models": {}, "cost of moving": {}, "against LightGBM": {}}
    for name in (*MODELS, "both hospitals"):
        homes = ("AB",) if name == "both hospitals" else ("A", "B")
        out["models"][name] = {}
        for home in homes:
            for where in "AB":
                if name == "both hospitals":
                    found = pooled(lab, where)
                else:
                    found = row(lab, name, home, where)
                out["models"][name][f"{home} on {where}"] = found
    for name in MODELS:
        if name in RULES:
            continue
        out["cost of moving"][name] = {
            where: {
                "auc": auc_difference(
                    lab.groups[where, "test"],
                    lab.scores(name, where, where),
                    lab.scores(name, OTHER[where], where),
                ),
                "utility": utility_difference(
                    lab.groups[where, "test"],
                    list(zip(lab.scores(name, where, where), lab.cuts(name, where), strict=True)),
                    list(zip(lab.scores(name, OTHER[where], where), lab.cuts(name, OTHER[where]),
                             strict=True)),
                ),
            }
            for where in "AB"
        }  # fmt: skip
    for name in (*[m for m in MODELS if m != "boosting"], "both hospitals"):
        for home in "AB":
            for where in "AB":
                own = "AB" if name == "both hospitals" else home
                out["against LightGBM"].setdefault(name, {})[f"{home} on {where}"] = auc_difference(
                    lab.groups[where, "test"],
                    lab.scores(name, own, where),
                    lab.scores("boosting", home, where),
                )
    return out


def pooled(lab: Lab, where: str) -> dict:
    g = lab.groups[where, "test"]
    scores = lab.scores("both hospitals", "AB", where)
    cuts = lab.cuts("both hospitals", "AB", where)
    return {
        "auc": mean(metrics.auc(g.y, s) for s in scores),
        "utility": mean(
            metrics.utility(g.y, g.at, s >= c) for s, c in zip(scores, cuts, strict=True)
        ),
        "ece": mean((metrics.ece(g.y, s) for s in scores), 5),
    }


def ward(lab: Lab) -> dict:
    """The alarms of LightGBM with the cut of the home hospital, and with one that rings as often as
    at home."""
    out = {}
    for name in ("sirs", "boosting"):
        for home in "AB":
            for where in "AB":
                g = lab.groups[where, "test"]
                found = [
                    metrics.ward(g.y, g.at, s >= c)
                    for s, c in zip(
                        lab.scores(name, home, where), lab.cuts(name, home), strict=True
                    )
                ]
                out.setdefault(name, {})[f"{home} on {where}"] = {
                    k: mean((f[k] for f in found), 2) for k in found[0]
                }
    return out


def calibration(lab: Lab) -> dict:
    out = {}
    for home in "AB":
        for where in "AB":
            g, s = lab.groups[where, "test"], lab.scores("boosting", home, where)[0]
            out[f"{home} on {where}"] = {
                "curve": [
                    {k: round(v, 5) for k, v in b.items()} for b in metrics.curve(g.y, s, 10)
                ],
                "truth": round(float(g.y.mean()), 5),
            }
    return out


def repair(lab: Lab) -> dict:
    """LightGBM in a new hospital, corrected with a few of its patients."""
    out = {}
    for where in "AB":
        home = OTHER[where]
        g, new = lab.groups[where, "test"], lab.groups[where, "tune"]
        s, known = (
            lab.scores("boosting", home, where)[0],
            lab.scores("boosting", home, where, "tune")[0],
        )
        cut, r = lab.cuts("boosting", home)[0], np.random.default_rng(3)
        own = lab.scores("boosting", where, where)[0]
        found = {
            "as it came": {
                "ece": round(metrics.ece(g.y, s), 5),
                "loss": round(metrics.log_loss(g.y, s), 5),
                "utility": round(metrics.utility(g.y, g.at, s >= cut), 4),
            },
            "a model of this hospital": {
                "ece": round(metrics.ece(g.y, own), 5),
                "loss": round(metrics.log_loss(g.y, own), 5),
                "utility": round(
                    metrics.utility(g.y, g.at, own >= lab.cuts("boosting", where)[0]), 4
                ),
            },
        }
        rows_of = np.split(np.arange(len(new.y)), np.flatnonzero(new.at == 0)[1:])
        for size in SIZES:
            tries = {k: [] for k in ("ece, intercept", "ece, slope and intercept",
                                     "loss, intercept", "loss, slope and intercept",
                                     "utility, new cut")}  # fmt: skip
            without = 0
            for _ in range(REPAIRS):
                rows = np.concatenate([rows_of[i] for i in r.choice(new.patients, size, False)])
                y, p = new.y[rows], known[rows]
                if not y.any():  # no sepsis among these patients: nothing to learn from
                    without += 1
                    slope, shift, only, better = 1.0, 0.0, 0.0, cut
                else:
                    slope, shift = metrics.line(y, p)
                    only = intercept_only(y, p)
                    better = metrics.best_threshold(y, new.at[rows], p)
                for name, (a, b) in (("intercept", (1.0, only)),
                                     ("slope and intercept", (slope, shift))):  # fmt: skip
                    q = metrics.redraw(s, a, b)
                    tries[f"ece, {name}"].append(metrics.ece(g.y, q))
                    tries[f"loss, {name}"].append(metrics.log_loss(g.y, q))
                tries["utility, new cut"].append(metrics.utility(g.y, g.at, s >= better))
            found[str(size)] = {
                k: {"mean": mean(v, 5), "low": round(float(np.percentile(v, 5)), 5),
                    "high": round(float(np.percentile(v, 95)), 5)}
                for k, v in tries.items()
            } | {"draws without sepsis": without}  # fmt: skip
        out[f"{home} on {where}"] = found
    return out


def intercept_only(y: np.ndarray, p: np.ndarray) -> float:
    """The shift that makes the mean probability right (Newton's method)."""
    z, b = metrics.logit(p), 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(z + b)))
        step = (y - q).sum() / (q * (1 - q)).sum()
        b += np.clip(step, -1, 1)
        if abs(step) < 1e-8:
            break
    return float(b)


def benefit(lab: Lab) -> dict:
    """Net benefit per 1,000 hours."""
    out = {}
    for where in "AB":
        g, home = lab.groups[where, "test"], OTHER[where]
        lines = {
            "a model of this hospital": lab.scores("boosting", where, where)[0],
            "the model of the other hospital": lab.scores("boosting", home, where)[0],
            "an alarm in every hour": np.ones(len(g.y)),
        }
        new = lab.groups[where, "tune"]
        fix = metrics.line(new.y, lab.scores("boosting", home, where, "tune")[0])
        lines["the other hospital's, recalibrated"] = metrics.redraw(
            lines["the model of the other hospital"], *fix
        )
        out[where] = {
            name: [round(metrics.net_benefit(g.y, p, t), 3) for t in THRESHOLDS]
            for name, p in lines.items()
        }
    return out


def staff(lab: Lab) -> dict:
    """What the pattern of the measurements adds to the values."""
    out = {}
    for home in "AB":
        for where in "AB":
            g = lab.groups[where, "test"]
            full = lab.scores("boosting", home, where)
            found = {"values and pattern": {"auc": mean(metrics.auc(g.y, s) for s in full)}}
            for name in list(features.KINDS)[1:]:
                scores = lab.scores(name, home, where)
                found[name] = {
                    "auc": mean(metrics.auc(g.y, s) for s in scores),
                    "against all inputs": auc_difference(g, scores, full),
                }
            out[f"{home} on {where}"] = found
    out["cost of moving"] = {}  # not in the plan
    for name in features.KINDS:
        job = "boosting" if name == "values and pattern" else name
        out["cost of moving"][name] = {
            where: auc_difference(
                lab.groups[where, "test"],
                lab.scores(job, where, where),
                lab.scores(job, OTHER[where], where),
            )
            for where in "BA"
        }
    return out


def along_the_stay(lab: Lab) -> dict:
    """AUROC and calibration by hour of the stay: the only time that the record has."""
    out = {}
    for home in "AB":
        for where in "AB":
            g, s = lab.groups[where, "test"], lab.scores("boosting", home, where)[0]
            hour, lines = g.table[HOUR].to_numpy(), []
            for low, high in ((1, 12), (13, 24), (25, 48), (49, 96), (97, 400)):
                here = (hour >= low) & (hour <= high)
                lines.append(
                    {
                        "hours": f"{low} to {high}" if high < 400 else f"from {low}",
                        "auc": round(metrics.auc(g.y[here], s[here]), 4),
                        "truth": round(float(g.y[here].mean()), 5),
                        "said": round(float(s[here].mean()), 5),
                    }
                )
            out[f"{home} on {where}"] = lines
    return out


def psi(a: np.ndarray, b: np.ndarray, bins: int = 10) -> float:
    """Population stability index; missing values are a group of their own."""
    seen = a[~np.isnan(a)]
    cuts = np.unique(np.quantile(seen, np.linspace(0, 1, bins + 1)[1:-1])) if len(seen) else []
    x, y = (
        np.append(np.bincount(np.searchsorted(cuts, v[~np.isnan(v)]), minlength=len(cuts) + 1),
                  np.isnan(v).sum()) / len(v)
        for v in (a, b)
    )  # fmt: skip
    x, y = np.maximum(x, 1e-4), np.maximum(y, 1e-4)
    return float(((y - x) * np.log(y / x)).sum())


def shift(lab: Lab) -> dict:
    """Which inputs differ between the hospitals, and what the scores make of it."""
    a, b = (features.build(lab.groups[h, "tune"].table) for h in "AB")
    moved = {c: psi(a[c].to_numpy(), b[c].to_numpy()) for c in a}
    groups = {"values": features.values(lab.groups["A", "tune"].table.head(50)).columns}
    groups["pattern"] = [c for c in a if c not in set(groups["values"])]
    out = {
        "highest": {c: round(v, 3) for c, v in sorted(moved.items(), key=lambda i: -i[1])[:10]},
        "over 0.25": {
            g: {"inputs": sum(moved[c] > 0.25 for c in cs), "of": len(cs)}
            for g, cs in groups.items()
        },
    }
    for home in "AB":
        at_home = lab.scores("boosting", home, home, "tune")[0]
        away = lab.scores("boosting", home, OTHER[home], "tune")[0]
        same = lab.scores("boosting", home, home)[0]
        out[f"scores of the model of {home}"] = {
            "in the other hospital": round(psi(at_home, away), 3),
            "other patients at home": round(psi(at_home, same), 3),
        }
    return out


def people(lab: Lab) -> dict:
    """The model at home and away for groups of patients."""
    out = {}
    for home in "AB":
        for where in "AB":
            g, s = lab.groups[where, "test"], lab.scores("boosting", home, where)[0]
            cut = lab.cuts("boosting", home)[0]
            age, man = g.table["Age"].to_numpy(), g.table["Gender"].to_numpy() == 1
            lines = {}
            for name, here in (("under 50", age < 50), ("50 to 69", (age >= 50) & (age < 70)),
                               ("70 and older", age >= 70), ("women", ~man),
                               ("men", man)):  # fmt: skip
                w = metrics.ward(g.y[here], g.at[here], s[here] >= cut)
                lines[name] = {
                    "auc": round(metrics.auc(g.y[here], s[here]), 4),
                    "patients": w["patients"],
                    "with sepsis": w["with sepsis"],
                    "caught": round(w["caught"] / w["with sepsis"], 4),
                    "healthy with an alarm": round(
                        w["patients without sepsis and with an alarm"], 4
                    ),
                }
            out[f"{home} on {where}"] = lines
    return out


def controls(lab: Lab) -> dict:
    out = {}
    for home in "AB":
        g, full = lab.groups[home, "test"], lab.scores("boosting", home, home)
        away = lab.groups[OTHER[home], "test"]
        out[home] = {
            "labels shuffled": round(
                metrics.auc(g.y, lab.scores("labels shuffled", home, home)[0]), 4
            ),
            "looks ahead": auc_difference(g, lab.scores("looks ahead", home, home), full),
            "hour alone": round(metrics.auc(g.y, lab.scores("hour alone", home, home)[0]), 4),
            "hour alone, away": round(
                metrics.auc(away.y, lab.scores("hour alone", home, OTHER[home])[0]), 4
            ),
            "with the hour": auc_difference(g, lab.scores("with the hour", home, home), full),
            "split by hour": auc_difference(g, lab.scores("split by hour", home, home), full),
        }
    mixed = Lab(run.made_up(lab.table, 7))
    for where in "AB":
        g = mixed.groups[where, "test"]
        out[where]["made-up hospitals, cost of moving"] = auc_difference(
            g,
            mixed.scores("made-up hospitals", where, where),
            mixed.scores("made-up hospitals", OTHER[where], where),
        )
    return out


def never_measured(lab: Lab) -> dict:
    """Why the probabilities of the logistic regression are far off in B. Hospital A has no EtCO2,
    so its weights were never learned; B has it. Asked after the test, on the tune patients of B."""
    past = lab.table[(lab.table["part"] == "train") & (lab.table[HOSPITAL] == "A")]
    g = lab.groups["B", "tune"]
    model = run.make("logistic", "A").fit(features.build(past), past[LABEL].to_numpy())
    blank = g.table.assign(EtCO2=np.float32("nan"))
    return {"share of hours": round(float(g.y.mean()), 5)} | {
        name: {
            "auc": round(metrics.auc(g.y, s), 4),
            "mean probability": round(float(s.mean()), 5),
            "ece": round(metrics.ece(g.y, s), 5),
        }
        for name, s in (
            ("as it came", model.score(features.build(g.table))),
            ("without EtCO2", model.score(features.build(blank))),
        )
    }


def costs(lab: Lab) -> dict:
    out = {}
    for name in ("logistic", "boosting", "network", "foundation"):
        n = lab.note(name, "A")
        out[name] = {
            "trained on": run.READS if name == "foundation" else n["trained on"],
            "fit, seconds": n["fit"],
            "seconds for 1,000": round(n["score"] / n["scored"] * 1000, 3),
        }
    return out


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    lab = Lab(run.everyone())
    test = {h: lab.groups[h, "test"] for h in "AB"}
    result = {
        "test": {
            h: {
                "patients": g.patients,
                "hours": len(g.y),
                "with sepsis": int(np.bincount(g.stay, g.y).astype(bool).sum()),
                "share of hours": round(float(g.y.mean()), 5),
            }
            for h, g in test.items()
        },
        "thresholds": THRESHOLDS,
    }
    for name, part in (
        ("moving", moving), ("ward", ward), ("calibration", calibration), ("repair", repair),
        ("net benefit", benefit), ("staff", staff), ("along the stay", along_the_stay),
        ("shift", shift), ("people", people), ("controls", controls), ("costs", costs),
        ("never measured at home", never_measured),
    ):  # fmt: skip
        result[name] = part(lab)
        print(name, flush=True)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "measured.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
