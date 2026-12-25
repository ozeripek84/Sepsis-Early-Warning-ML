"""What the model may know at hour t: only what was written down until t.

Two kinds of inputs, kept apart on purpose. *Values* say how the patient is. The *pattern* says what
the staff measured and when, and with that what they suspected.
"""

import numpy as np
import pandas as pd

from .data import ABOUT, HOUR, LABS, PATIENT, VITALS

WINDOW = 6  # hours, for vital signs
LONG_AGO = 25  # hours since the last measurement: 25 means more than a day, or never
STATIC = ["Age", "Gender", "HospAdmTime"]
# Not used: the hour of the stay (see evals/run.py for what it gives away) and the name of the unit
LEFT_OUT = [HOUR, *(c for c in ABOUT if c not in STATIC)]


def positions(patient: pd.Series) -> np.ndarray:
    """The row number within each patient, from 0. The rows of a patient follow each other."""
    code = pd.factorize(patient)[0]
    if (np.diff(code) < 0).any():
        raise ValueError("The rows of a patient must follow each other.")
    first = np.flatnonzero(np.r_[True, np.diff(code) != 0])
    return np.arange(len(code)) - np.repeat(first, np.diff(np.r_[first, len(code)]))


def back(x: np.ndarray, hours: int, at: np.ndarray) -> np.ndarray:
    """The value some hours earlier, missing where the stay had not begun."""
    if not hours:
        return x
    out = np.full_like(x, np.nan)
    out[hours:] = x[:-hours]
    out[at < hours] = np.nan
    return out


def last_known(x: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The last measured value, and how many hours ago that was (missing: never)."""
    rows = np.arange(len(x))[:, None]
    seen = np.where(np.isnan(x), -1, rows)
    seen = np.maximum.accumulate(seen, axis=0)
    start = (np.arange(len(x)) - at)[:, None]
    ours = seen >= start  # not one of the patient before
    value = np.where(ours, np.take_along_axis(x, np.maximum(seen, 0), axis=0), np.nan)
    return value, np.where(ours, rows - seen, np.nan)


def values(table: pd.DataFrame) -> pd.DataFrame:
    """How the patient is: last values, the past hours of the vital signs, changes."""
    at = positions(table[PATIENT])
    out = {c: table[c].to_numpy(dtype="float32") for c in STATIC}
    vital = table[VITALS].to_numpy(dtype="float32")
    now, _ = last_known(vital, at)
    past = np.stack([back(vital, k, at) for k in range(WINDOW)])
    none = np.isnan(past).all(axis=0)
    filled = np.where(np.isnan(past), 0, past)
    count = np.maximum((~np.isnan(past)).sum(axis=0), 1)
    mean = np.where(none, np.nan, filled.sum(axis=0) / count)
    low = np.where(none, np.nan, np.where(np.isnan(past), np.inf, past).min(axis=0))
    high = np.where(none, np.nan, np.where(np.isnan(past), -np.inf, past).max(axis=0))
    change = now - back(now, WINDOW, at)
    for i, c in enumerate(VITALS):
        out |= {c: now[:, i], f"{c} mean": mean[:, i], f"{c} low": low[:, i]}
        out |= {f"{c} high": high[:, i], f"{c} change": change[:, i]}
    lab = table[LABS].to_numpy(dtype="float32")
    now_lab, _ = last_known(lab, at)
    before = np.where(
        np.isnan(lab), np.nan, back(now_lab, 1, at)
    )  # at a measurement: the one before
    step, _ = last_known(np.where(np.isnan(lab), np.nan, lab - before), at)
    for i, c in enumerate(LABS):
        out |= {c: now_lab[:, i], f"{c} change": step[:, i]}
    out["shock index"] = now[:, VITALS.index("HR")] / np.maximum(now[:, VITALS.index("SBP")], 1)
    return pd.DataFrame(out, index=table.index).astype("float32")


def pattern(table: pd.DataFrame) -> pd.DataFrame:
    """What was measured and when, without any value."""
    at = positions(table[PATIENT])
    _, ago = last_known(table[VITALS + LABS].to_numpy(dtype="float32"), at)
    ago = np.where(np.isnan(ago) | (ago >= LONG_AGO), LONG_AGO, ago)
    out = {f"{c} hours ago": ago[:, i] for i, c in enumerate(VITALS + LABS)}
    lab = ago[:, len(VITALS) :]
    for hours in (1, 6, 24):
        out[f"kinds of labs in {hours} h"] = (lab < hours).sum(axis=1)
    return pd.DataFrame(out, index=table.index).astype("float32")


KINDS = {
    "values and pattern": "all inputs; a value that was never measured is missing",
    "values, gaps visible": "no pattern, but a value that was never measured is missing",
    "values, gaps filled": "never measured: the median of the home hospital, as if it were normal",
    "pattern only": "no value at all, only what was measured and when",
}


def build(table: pd.DataFrame, kind: str = "values and pattern") -> pd.DataFrame:
    if kind == "pattern only":
        return pattern(table)
    x = values(table)
    return pd.concat([x, pattern(table)], axis=1) if kind == "values and pattern" else x


def fill(x: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    return x.fillna(medians).fillna(0)


def check_causal(make, table: pd.DataFrame, patients: int = 50, seed: int = 0) -> None:
    """Cuts stays off at a random hour. If an input before the cut changes, it knew the future."""
    r = np.random.default_rng(seed)
    some = r.choice(table[PATIENT].unique(), min(patients, table[PATIENT].nunique()), replace=False)
    whole = table[table[PATIENT].isin(some)]
    at = positions(whole[PATIENT])
    length = whole.groupby(PATIENT, sort=False)[HOUR].transform("size").to_numpy()
    keep = pd.Series(r.random(len(some)), index=some)[whole[PATIENT]].to_numpy()
    cut = whole[at < np.maximum(np.floor(keep * length), 1)]
    a, b = make(whole).loc[cut.index], make(cut)
    same = (a == b) | (a.isna() & b.isna())
    guilty = [c for c in a if not same[c].all()]
    if guilty:
        raise ValueError(f"These inputs change when later hours are taken away: {guilty}")
