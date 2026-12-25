"""Who is in which part. The record has no date, so there is no split in time: a patient belongs to
one part with all their hours, decided by their name alone."""

import hashlib

import numpy as np
import pandas as pd

from .data import PATIENT

PARTS = {"train": range(6), "tune": range(6, 8), "test": range(8, 10)}


def part(patient: pd.Series) -> np.ndarray:
    """train (six in ten), tune (two): settings, cuts and calibration, test (two): once."""
    names = patient.unique()
    tenth = {n: int(hashlib.sha256(n.encode()).hexdigest(), 16) % 10 for n in names}
    where = {t: name for name, tenths in PARTS.items() for t in tenths}
    return patient.map({n: where[t] for n, t in tenth.items()}).to_numpy()


def take(table: pd.DataFrame, name: str) -> pd.DataFrame:
    return table[part(table[PATIENT]) == name]
