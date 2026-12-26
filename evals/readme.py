"""Writes the tables, the charts and every number of the README and the model card from
evals/results/. With --check it changes nothing and stops if a number on the page is not the one
that was measured.

uv run python evals/readme.py [--check]
"""

import json
import re
import sys

import charts

from sepsis_warning.data import ROOT

RESULTS = ROOT / "evals" / "results"
PAGES = [ROOT / "README.md", ROOT / "docs" / "MODEL_CARD.md"]
MODELS = {
    "sirs": "SIRS, 0 to 4 points",
    "qsofa": "qSOFA without the mental state",
    "logistic": "Logistic regression",
    "boosting": "LightGBM",
    "network": "GRU network",
    "foundation": "TabICLv2",
}
WAYS = ["A on A", "A on B", "B on B", "B on A"]


def pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def f3(v: float) -> str:
    return f"{v:.3f}"


def shown(d: dict) -> bool:
    return d["low"] > 0 or d["high"] < 0


def gap(d: dict) -> str:
    """A difference with its interval."""
    text = f"{d['difference']:+.3f} ({d['low']:+.3f} to {d['high']:+.3f})"
    return text if shown(d) else text + ", not shown"


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] + ["---:"] * (len(head) - 1), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)


def models_table(m: dict, what: str) -> str:
    found = m["moving"]["models"]
    rows = [[name, *(f3(found[key][w][what]) for w in WAYS)] for key, name in MODELS.items()]
    both = found["both hospitals"]
    rows.append(["LightGBM, trained in both", f3(both["AB on A"][what]), "",
                 f3(both["AB on B"][what]), ""])  # fmt: skip
    head = ["Model", "A, stays at home", "A, moves to B", "B, stays at home", "B, moves to A"]
    return table(head, rows)


def moving_table(m: dict) -> str:
    found = m["moving"]["cost of moving"]
    return table(
        ["Model", "AUROC, in B", "AUROC, in A", "Score of the challenge, in B", "in A"],
        [[MODELS[k], *(gap(v[w][what]) for what in ("auc", "utility") for w in "BA")]
         for k, v in found.items()],
    )  # fmt: skip


def against_table(m: dict) -> str:
    found = m["moving"]["against LightGBM"]
    names = {k: MODELS[k] for k in ("logistic", "network", "foundation")}
    names["both hospitals"] = "LightGBM, trained in both"
    return table(
        ["AUROC minus that of LightGBM", *WAYS],
        [[name, *(gap(found[k][w]) for w in WAYS)] for k, name in names.items()],
    )


def calibration_table(m: dict) -> str:
    found, rows = m["moving"]["models"], []
    for key in ("logistic", "boosting", "network", "foundation"):
        for w in WAYS:
            v = found[key][w]
            rows.append(
                [f"{MODELS[key]}, {w}", pct(v["mean probability"]),
                 pct(m["test"][w[-1]]["share of hours"]),
                 f"{v['ece']:.4f}", f"{v['slope']:.2f}"]
            )  # fmt: skip
    return table(["Model and way", "Mean risk said", "Seen", "ECE", "Slope (right: 1)"], rows)


def repair_table(m: dict) -> str:
    rows = []
    for way, found in m["repair"].items():
        for key, v in found.items():
            if key in ("as it came", "a model of this hospital"):
                rows.append([f"{way}, {key}", f"{v['ece']:.4f}", "", f"{v['utility']:.3f}"])
            else:
                e = v["ece, slope and intercept"]
                u = v["utility, new cut"]
                rows.append(
                    [f"{way}, {key} patients",
                     f"{e['mean']:.4f} ({e['low']:.4f} to {e['high']:.4f})",
                     f"{v['ece, intercept']['mean']:.4f}",
                     f"{u['mean']:.3f} ({u['low']:.3f} to {u['high']:.3f})"]
                )  # fmt: skip
    head = ["Labelled patients of the new hospital", "ECE, new slope and intercept"]
    return table([*head, "ECE, new intercept", "Score of the challenge, new cut"], rows)


def ward_table(m: dict) -> str:
    rows = []
    for key in ("sirs", "boosting"):
        for w in WAYS:
            v = m["ward"][key][w]
            hours = v["hours before the onset, median"]
            rows.append(
                [f"{MODELS[key].split(',')[0]}, {w}", f"{v['alarms per 100 patient days']:.0f}",
                 f"{v['caught']:.0f} of {v['with sepsis']:.0f}",
                 f"{v['false alarms per caught patient']:.0f}", f"{hours:.0f} h",
                 pct(v["patients without sepsis and with an alarm"])]
            )  # fmt: skip
    return table(
        ["Model and way", "Alarms per 100 patient days", "Caught in time",
         "False alarms per caught patient", "First right alarm before the onset, median",
         "Patients without sepsis who set off an alarm"], rows,
    )  # fmt: skip


def staff_table(m: dict) -> str:
    kinds = {"values and pattern": "values and pattern", "values, gaps visible": "values, gaps "
             "visible", "values, gaps filled": "values, gaps filled", "pattern only":
             "pattern only, not a single value"}  # fmt: skip
    rows = []
    for key, name in kinds.items():
        cells = []
        for w in WAYS:
            v = m["staff"][w][key]
            cells.append(f3(v["auc"]))
        rows.append([name, *cells])
    return table(["Inputs of LightGBM", *WAYS], rows)


def staff_gaps(m: dict) -> str:
    kinds = ("values, gaps visible", "values, gaps filled", "pattern only")
    return table(
        ["AUROC minus that with all inputs", *WAYS],
        [[k, *(gap(m["staff"][w][k]["against all inputs"]) for w in WAYS)] for k in kinds],
    )


def staff_moving(m: dict) -> str:
    found = m["staff"]["cost of moving"]
    return table(
        ["Inputs of LightGBM", "lost from A to B", "lost from B to A"],
        [[k, *(gap(v[w]) for w in "BA")] for k, v in found.items()],
    )


def benefit_table(m: dict) -> str:
    rows = []
    for where, lines in m["net benefit"].items():
        for name, v in lines.items():
            rows.append([f"in {where}: {name}", *(f"{x:.2f}" for x in v)])
    return table(["Per 1,000 hours", *(f"{100 * t:g}%" for t in m["thresholds"])], rows)


def stay_table(m: dict) -> str:
    found = m["along the stay"]
    rows = []
    for i, line in enumerate(found["A on A"]):
        rows.append([line["hours"], *(f3(found[w][i]["auc"]) for w in WAYS)])
    return table(["Hour in intensive care", *WAYS], rows)


def shift_table(m: dict) -> str:
    return table(
        ["Input", "PSI from A to B"], [[k, f"{v:.2f}"] for k, v in m["shift"]["highest"].items()]
    )


def people_table(m: dict) -> str:
    rows = []
    for w in ("A on A", "A on B"):
        for name, v in m["people"][w].items():
            rows.append(
                [f"{w}, {name}", v["patients"], v["with sepsis"], f3(v["auc"]), pct(v["caught"]),
                 pct(v["healthy with an alarm"])]
            )  # fmt: skip
    return table(
        ["Way and group", "Patients", "With sepsis", "AUROC", "Caught in time",
         "Without sepsis, with an alarm"], rows,
    )  # fmt: skip


def pilot_table(m: dict) -> str:
    return table(
        ["Model", "Hours read", "AUROC", "Reads or trains, s", "1,000 answers, s"],
        [[p["model"], f"{p['hours read']:,}", f3(p["auc"]), p["fit, seconds"],
          p["score 1,000, seconds"]]
         for p in sorted(m["pilot"], key=lambda p: (p["hours read"], p["model"]))],
    )  # fmt: skip


def cost_table(m: dict) -> str:
    return table(
        ["Model", "Hours of training", "Training, s", "1,000 answers, s"],
        [[MODELS[k], f"{c['trained on']:,}", c["fit, seconds"], c["seconds for 1,000"]]
         for k, c in m["costs"].items()],
    )  # fmt: skip


TABLES = {
    "auroc": lambda m: models_table(m, "auc"),
    "utility": lambda m: models_table(m, "utility"),
    "moving": moving_table,
    "against": against_table,
    "calibration": calibration_table,
    "repair": repair_table,
    "ward": ward_table,
    "staff": staff_table,
    "staff, differences": staff_gaps,
    "staff, moving": staff_moving,
    "net benefit": benefit_table,
    "along the stay": stay_table,
    "shift": shift_table,
    "people": people_table,
    "pilot": pilot_table,
    "costs": cost_table,
}
SHOW = {
    "pct": pct,
    "gap": gap,
    "f3": f3,
    "n": lambda v: f"{v:,}",
    "f0": lambda v: f"{v:.0f}",
    "f1": lambda v: f"{v:.1f}",
    "f2": lambda v: f"{v:.2f}",
    "f4": lambda v: f"{v:.4f}",
}


def value(m: dict, path: str) -> str:
    """'delays/models/boosting/1/recall in budget/mean:pct' is one number of the results."""
    path, how = path.rsplit(":", 1)
    for step in path.split("/"):
        m = m[int(step)] if isinstance(m, list) else m[step]
    return SHOW[how](m)


def fill(page: str, m: dict) -> str:
    def block(found) -> str:
        return f"<!-- table {found[1]} -->\n{TABLES[found[1]](m)}\n<!-- /table -->"

    page = re.sub(r"<!-- table (.+?) -->\n.*?<!-- /table -->", block, page, flags=re.S)
    return re.sub(
        r"<!--=(.+?)-->.*?<!--/-->", lambda f: f"<!--={f[1]}-->{value(m, f[1])}<!--/-->", page
    )


def results() -> dict:
    m = json.loads((RESULTS / "measured.json").read_text())
    for name in ("pilot", "shipped"):
        m[name] = json.loads((RESULTS / f"{name}.json").read_text())
    return m


def main() -> None:
    m, wrong = results(), []
    for name, svg in charts.draw(m).items():
        file = ROOT / "docs" / name
        if not file.exists() or file.read_text() != svg:
            wrong.append(name)
            if "--check" not in sys.argv:
                file.write_text(svg)
    for page in PAGES:
        old = page.read_text()
        new = fill(old, m)
        if old != new:
            wrong.append(page.name)
            if "--check" not in sys.argv:
                page.write_text(new)
    if "--check" in sys.argv and wrong:
        raise SystemExit(f"Not the measured numbers: {', '.join(wrong)}")
    print("changed: " + ", ".join(wrong) if wrong else "every number is the measured one")


if __name__ == "__main__":
    main()
