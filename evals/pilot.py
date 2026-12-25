"""How many hours can TabICLv2 read on a free machine, and does it help? Hospital A, its train and
tune patients only. One size per job, since a size that is too big breaks the machine.

uv run --extra deep python evals/pilot.py --share 1/4     (the first size)
uv run python evals/pilot.py --join                       (all of them become pilot.json)
"""

import argparse
import json
import resource
import time

import numpy as np

from sepsis_warning import data, features, metrics, models, split

SIZES = (3_000, 5_000, 10_000, 20_000)
RESULTS = data.ROOT / "evals" / "results"
PATIENTS = 500  # of the tune part that are scored


def join() -> None:
    parts = [RESULTS / f"pilot-{size}.json" for size in SIZES]
    rows = [row for p in parts if p.exists() for row in json.loads(p.read_text())]
    lines = ",\n".join(json.dumps(r) for r in rows)
    (RESULTS / "pilot.json").write_text(f"[\n{lines}\n]\n")
    for p in parts:
        p.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", default="1/4")
    parser.add_argument("--join", action="store_true")
    args = parser.parse_args()
    if args.join:
        return join()
    size = SIZES[int(args.share.split("/")[0]) - 1]
    whole, rows = data.load("A"), []
    train, tune = split.take(whole, "train"), split.take(whole, "tune")
    tune = tune[tune[data.PATIENT].isin(tune[data.PATIENT].unique()[:PATIENTS])]
    x, y = features.build(train), train[data.LABEL].to_numpy()
    new, truth = features.build(tune), tune[data.LABEL].to_numpy()

    def judge(name, read, model, past) -> None:
        start = time.perf_counter()
        model.fit(x.iloc[past], y[past])
        middle = time.perf_counter()
        score = model.score(new)
        rows.append({
            "model": name, "hours read": read, "auc": round(metrics.auc(truth, score), 4),
            "fit, seconds": round(middle - start, 1),
            "score 1,000, seconds": round((time.perf_counter() - middle) / len(new) * 1000, 2),
            "peak memory, GB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
        })  # fmt: skip
        print(rows[-1], flush=True)
        RESULTS.mkdir(exist_ok=True)
        lines = ",\n".join(json.dumps(r) for r in rows)
        (RESULTS / f"pilot-{size}.json").write_text(f"[\n{lines}\n]\n")

    settings = models.tuned("boosting A")["settings"]
    # Leaves of 3,000 hours do not fit into 3,000 hours: the smallest leaf shrinks with the sample.
    leaf = max(5, round(settings["min_child_samples"] * size / len(y)))
    few = settings | {"min_child_samples": leaf}
    judge("LightGBM", size, models.Boosting(few), models.sample(y, size))
    judge("TabICLv2", size, models.Foundation(size), np.arange(len(y)))
    if size == SIZES[0]:
        judge("LightGBM", len(y), models.Boosting(settings), np.arange(len(y)))


if __name__ == "__main__":
    main()
