"""uv run sepsis train | predict | visit | recalibrate | serve"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import data, metrics, product, split


def stays(args) -> pd.DataFrame:
    """The files of a folder in the format of the challenge, or the test patients of a hospital."""
    if args.folder:
        files = {f.stem: f.read_bytes() for f in sorted(args.folder.glob("*.psv"))}
        if not files:
            raise SystemExit(f"There is no .psv file in {args.folder}.")
        return data.join(files, args.where)
    return split.take(data.load(args.where), "test")


def train(args) -> None:
    ours = product.train(data.load(args.home), args.home)
    product.save(ours, args.model)
    keys = ("home", "patients", "hours", "share of hours before sepsis", "cut")
    print(json.dumps({k: ours.about[k] for k in keys}, indent=1))


def predict(args) -> None:
    ours, table = product.load(args.model), stays(args)
    score = ours.score(table)
    out = table[[data.PATIENT, data.HOUR]].assign(risk=score, over_cut=score >= ours.about["cut"])
    out.to_csv(args.out or sys.stdout, index=False, float_format="%.6f")


def visit(args) -> None:
    print(json.dumps(product.visit(product.load(args.model), stays(args)), indent=1))


def recalibrate(args) -> None:
    table = split.take(data.load(args.where), "tune")
    some = table[table[data.PATIENT].isin(table[data.PATIENT].unique()[: args.patients])]
    ours = product.recalibrate(product.load(args.model), some)
    product.save(ours, args.model)
    slope, intercept = ours.line
    print(f"{args.patients} patients of {args.where}: slope {slope:.3f}, intercept {intercept:.3f}")


def gate(args) -> None:
    """Red when the model is worse than it was."""
    ours, table = product.load(args.model), stays(args)
    found = metrics.auc(table[data.LABEL].to_numpy(), ours.score(table))
    print(f"AUROC in hospital {args.where}: {found:.4f}, floor {args.floor}")
    if found < args.floor:
        raise SystemExit("The model is worse than the floor.")


def serve(args) -> None:
    import uvicorn

    from .service import create

    uvicorn.run(create(args.model), host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="sepsis", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def add(name: str, run, text: str, where: str = "") -> argparse.ArgumentParser:
        p = commands.add_parser(name, help=text)
        p.set_defaults(run=run)
        p.add_argument("--model", type=Path, default=product.FOLDER, help="folder of the model")
        if where:
            p.add_argument("--where", choices=["A", "B"], default=where, help="hospital")
        return p

    p = add("train", train, "train in one hospital")
    p.add_argument("--home", choices=["A", "B"], default="A")
    for name, run, text in (
        ("predict", predict, "the risk of every hour"),
        ("visit", visit, "does the model fit this hospital?"),
        ("gate", gate, "stop if the AUROC is under a floor"),
    ):
        p = add(name, run, text, "B")
        p.add_argument("folder", nargs="?", type=Path, help="folder with .psv files; else the "
                       "test patients of --where")  # fmt: skip
        if name == "predict":
            p.add_argument("--out", type=Path, help="CSV file; the screen if left out")
        if name == "gate":
            p.add_argument("--floor", type=float, required=True)
    p = add("recalibrate", recalibrate, "new probabilities and cut from a few patients", "B")
    p.add_argument("--patients", type=int, default=200)
    p = add("serve", serve, "start the service")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    args.run(args)
