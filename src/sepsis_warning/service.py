"""A small service: the hours of a stay so far go in, the risk of the last hour comes out.

uv run sepsis serve
"""

from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, create_model

from . import metrics, product
from .data import ABOUT, HOUR, LABS, PATIENT, VITALS

# What a living adult can have at all, wide on purpose. Everything else must be zero or more.
RANGES = {
    "HR": (10, 350), "O2Sat": (10, 100), "Temp": (20, 45), "SBP": (20, 350), "MAP": (10, 300),
    "DBP": (5, 300), "Resp": (0, 120), "pH": (6.3, 8), "BaseExcess": (-60, 100),
    "FiO2": (0, 1), "SaO2": (10, 100),
}  # fmt: skip
NOTE = "A portfolio project. Not medical advice and not for the care of patients."


def bound(name: str):
    low, high = RANGES.get(name, (0, 100_000))
    return (float | None, Field(None, ge=low, le=high, allow_inf_nan=False))


Hour = create_model(
    "Hour",
    __config__=ConfigDict(extra="forbid"),
    **{name: bound(name) for name in VITALS + LABS},
)


class Stay(BaseModel):
    """One entry for each hour in intensive care, from the first to now; {}: nothing measured."""

    model_config = ConfigDict(extra="forbid")
    age: Annotated[float, Field(ge=14, le=120)]
    male: bool
    hours_in_hospital_before: Annotated[float, Field(ge=0, le=20_000)] = 0
    hours: Annotated[list[Hour], Field(min_length=1, max_length=400)]


class Answer(BaseModel):
    risk: float
    alarm: bool
    raised_by: list[str]
    outside_training_range: list[str]
    note: str = NOTE


def frame(stay: Stay) -> pd.DataFrame:
    table = pd.DataFrame([h.model_dump() for h in stay.hours], dtype="float32")
    n = len(table)
    about = [stay.age, float(stay.male), np.nan, np.nan, -stay.hours_in_hospital_before]
    for c, v in zip(ABOUT, about, strict=True):
        table[c] = np.full(n, v, dtype="float32")
    table.insert(0, PATIENT, "now")
    return table.assign(**{HOUR: np.arange(1, n + 1)})


def create(folder: Path = product.FOLDER) -> FastAPI:
    ours = product.load(folder)
    about = ours.about
    app = FastAPI(title="Sepsis warning", description=NOTE)

    @app.get("/health")
    def health() -> dict:
        keys = ("home", "patients", "hours", "cut")
        return {"status": "ok", "recalibrated": "line" in about} | {k: about[k] for k in keys}

    @app.post("/risk")
    def risk(stay: Stay) -> Answer:
        table = frame(stay)
        score = ours.score(table)
        last = table[VITALS + LABS + ["Age"]].ffill().iloc[-1]
        odd = [c for c, v in last.items() if not np.isnan(v) and not (
            about["limits"][c][0] <= round(float(v), 3) <= about["limits"][c][1])]  # fmt: skip
        rings = metrics.alarms(np.arange(len(table)), score >= about["cut"])
        return Answer(
            risk=float(score[-1]),
            alarm=bool(rings[-1]),
            raised_by=ours.reasons(table),
            outside_training_range=odd,
        )

    return app
