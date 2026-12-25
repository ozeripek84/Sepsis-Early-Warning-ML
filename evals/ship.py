"""Trains the two models that are shipped, in hospital A, and measures both on the test patients
of A and B. Writes web/model.json and evals/results/shipped.json.

uv run python evals/ship.py
"""

import json
import time

from sepsis_warning import data, features, metrics, product, split, webmodel
from sepsis_warning.data import LABEL, PATIENT


def judge(table, p, cut: float) -> dict:
    y, at = table[LABEL].to_numpy(), features.positions(table[PATIENT])
    return {
        "auc": round(metrics.auc(y, p), 4),
        "ece": round(metrics.ece(y, p), 5),
        "utility": round(metrics.utility(y, at, p >= cut), 4),
    }


def main() -> None:
    a, b = data.load("A"), data.load("B")
    test = {"A": split.take(a, "test"), "B": split.take(b, "test")}
    start = time.perf_counter()
    ours = product.train(a, "A")
    seconds = time.perf_counter() - start
    product.save(ours)
    small = webmodel.train(a, b)
    webmodel.save(small)
    new = product.recalibrate(ours, split.take(b, "tune"))
    found = {
        "full": {h: judge(t, ours.score(t), ours.about["cut"]) for h, t in test.items()}
        | {
            "B, recalibrated": judge(test["B"], new.score(test["B"]), new.about["cut"]),
            "train, seconds": round(seconds, 1),
            "size, MB": round((product.FOLDER / "model.txt").stat().st_size / 1e6, 2),
        },
        "browser": {
            h: judge(
                test[h],
                webmodel.score(small, webmodel.inputs(test[h]), way),
                small["hospitals"][way]["cut"],
            )
            for h, way in (("A", "home"), ("B", "away"))
        }
        | {"size, MB": round(webmodel.FILE.stat().st_size / 1e6, 2)},
        "visit to B": product.visit(ours, test["B"]),
    }
    (data.ROOT / "evals" / "results" / "shipped.json").write_text(
        json.dumps(found, indent=1) + "\n"
    )
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
