"""How many hours can TabICLv2 read on a free machine, and does it help? Hospital A, its train and
tune patients only.

uv run --extra deep python evals/pilot.py
"""

import json
import resource
import time

import numpy as np

from sepsis_warning import data, features, metrics, models, split

SIZES = (3_000, 10_000, 20_000)
PATIENTS = 500  # of the tune part that are scored


def main() -> None:
    whole, rows = data.load("A"), []
    train, tune = split.take(whole, "train"), split.take(whole, "tune")
    tune = tune[tune[data.PATIENT].isin(tune[data.PATIENT].unique()[:PATIENTS])]
    x, y = features.build(train), train[data.LABEL].to_numpy()
    new, truth = features.build(tune), tune[data.LABEL].to_numpy()

    def judge(name, size, model, past) -> None:
        start = time.perf_counter()
        model.fit(x.iloc[past], y[past])
        middle = time.perf_counter()
        score = model.score(new)
        rows.append({
            "model": name, "hours read": size, "auc": round(metrics.auc(truth, score), 4),
            "fit, seconds": round(middle - start, 1),
            "score 1,000, seconds": round((time.perf_counter() - middle) / len(new) * 1000, 2),
            "peak memory, GB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
        })  # fmt: skip
        print(rows[-1], flush=True)
        (data.ROOT / "evals" / "results").mkdir(exist_ok=True)
        lines = ",\n".join(json.dumps(r) for r in rows)
        (data.ROOT / "evals" / "results" / "pilot.json").write_text(f"[\n{lines}\n]\n")

    settings = models.tuned("boosting A")
    judge("LightGBM", len(y), models.Boosting(**settings), np.arange(len(y)))
    for size in SIZES:
        judge("LightGBM", size, models.Boosting(**settings), models.sample(y, size))
        judge("TabICLv2", size, models.Foundation(size), np.arange(len(y)))


if __name__ == "__main__":
    main()
