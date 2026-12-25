"""Invented stays with the columns of the real data, so that no test needs a download."""

import sys

import numpy as np
import pandas as pd
import pytest

from sepsis_warning import data

sys.path.insert(0, str(data.ROOT / "evals"))
USUAL = {"HR": (85, 15), "O2Sat": (97, 2), "Temp": (37, 0.6), "SBP": (120, 20), "MAP": (80, 12)}


def invent(stays: int = 300, hospital: str = "A", seed: int = 0, shift: float = 0.0):
    """One in five stays has sepsis: the heart gets faster and lactate is measured more often."""
    r, parts = np.random.default_rng(seed), []
    for s in range(stays):
        hours = int(r.integers(12, 50))
        septic = r.random() < 0.2
        onset = int(r.integers(8, hours + 4)) if septic else 10**6
        t = np.arange(hours)
        near = np.clip((t - onset + 12) / 12, 0, 1)
        part = {data.PATIENT: f"{hospital}{s:05d}", data.HOSPITAL: hospital}
        for c in data.VITALS:
            middle, wide = USUAL.get(c, (20, 4))
            x = r.normal(middle + shift, wide, hours) + (30 * near if c == "HR" else 0)
            x = np.minimum(x, 100) if c == "O2Sat" else x
            part[c] = np.where(r.random(hours) < (1.0 if c == "EtCO2" else 0.1), np.nan, x)
        for c in data.LABS:
            often = 0.08 + (0.3 * near if c == "Lactate" else 0)
            part[c] = np.where(r.random(hours) < often, r.normal(10 + shift, 3, hours), np.nan)
        part |= {"Age": float(r.integers(20, 90)), "Gender": float(r.integers(2))}
        part |= {"Unit1": np.nan, "Unit2": np.nan, "HospAdmTime": -float(r.integers(0, 90))}
        part |= {data.HOUR: t + 1, data.LABEL: (t >= onset - 6).astype("int8")}
        parts.append(pd.DataFrame(part))
    table = pd.concat(parts, ignore_index=True)
    return table.astype(dict.fromkeys(data.VITALS + data.LABS + data.ABOUT, "float32"))


@pytest.fixture(scope="session")
def home():
    return invent()


@pytest.fixture(scope="session")
def away():
    return invent(hospital="B", seed=1, shift=2.0)
