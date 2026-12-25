"""Settings for each home hospital, from its own train and tune patients only.

uv run --extra deep python evals/tune.py --share 1/2      (1: hospital A, 2: hospital B)
uv run python evals/tune.py --settle                      (the best ones become tuned.json)
"""

import argparse
import json
import time

import numpy as np

from sepsis_warning import data, features, metrics, models, split

TRIES = 30
RESULTS = data.ROOT / "evals" / "results"


def draw(r: np.random.Generator) -> dict:
    return {
        "n_estimators": int(r.choice([100, 200, 400, 800])),
        "learning_rate": float(r.choice([0.01, 0.02, 0.05, 0.1])),
        "num_leaves": int(r.choice([7, 15, 31, 63])),
        "min_child_samples": int(r.choice([50, 200, 1000, 3000])),
        "subsample": float(r.choice([0.5, 0.8])),
        "subsample_freq": 1,
        "colsample_bytree": float(r.choice([0.2, 0.5, 1.0])),
        "reg_lambda": float(r.choice([0.0, 1.0, 10.0, 100.0])),
    }


def settle() -> None:
    """The settings with the highest AUROC on the tune patients."""
    best = {}
    for home in "AB":
        tries = json.loads((RESULTS / f"tuning-{home}.json").read_text())
        for t in sorted(tries, key=lambda t: t["auc"]):
            best[f"{t['model']} {home}"] = {k: t[k] for k in ("settings", "auc", "utility")}
    lines = ",\n".join(f' "{name}": {json.dumps(b)}' for name, b in sorted(best.items()))
    models.TUNED.write_text("{\n" + lines + "\n}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", default="1/2")
    parser.add_argument("--settle", action="store_true")
    parser.add_argument("--only", nargs="*", help="models to try again; the rest is kept as it is")
    args = parser.parse_args()
    if args.settle:
        return settle()
    home = "AB"[int(args.share.split("/")[0]) - 1]
    whole = data.load(home)
    parts = {p: split.take(whole, p) for p in ("train", "tune")}
    x = {p: features.build(t) for p, t in parts.items()}
    y = {p: t[data.LABEL].to_numpy() for p, t in parts.items()}
    at = features.positions(parts["tune"][data.PATIENT])
    tries, file = [], RESULTS / f"tuning-{home}.json"
    if args.only:
        tries = [t for t in json.loads(file.read_text()) if t["model"] not in args.only]

    def judge(name: str, settings: dict, make) -> None:
        if args.only and name not in args.only:
            return
        start = time.perf_counter()
        score = make(**settings).fit(x["train"], y["train"], parts["train"]).score(
            x["tune"], parts["tune"]
        )  # fmt: skip
        found = {
            "home": home, "model": name, "settings": settings,
            "auc": round(metrics.auc(y["tune"], score), 4),
            "utility": round(metrics.utility(
                y["tune"], at, score >= metrics.best_threshold(y["tune"], at, score)), 4),
            "seconds": round(time.perf_counter() - start, 1),
        }  # fmt: skip
        tries.append(found)
        print(json.dumps(found), flush=True)
        RESULTS.mkdir(exist_ok=True)
        lines = ",\n".join(json.dumps(t) for t in tries)
        file.write_text(f"[\n{lines}\n]\n")

    for name, make in (("sirs", models.Sirs), ("qsofa", models.Qsofa)):
        judge(name, {}, make)
    for alpha in (100000.0, 10000.0, 1000.0, 100.0, 10.0):
        judge("logistic", {"alpha": alpha}, models.Logistic)
    r = np.random.default_rng(1)
    for _ in range(TRIES):
        judge("boosting", {"settings": draw(r)}, models.Boosting)
    for width, rounds in ((32, 10), (64, 10), (64, 20), (64, 40), (128, 20)):
        judge("network", {"width": width, "rounds": rounds}, models.Network)


if __name__ == "__main__":
    main()
