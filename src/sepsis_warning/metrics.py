"""Order, probabilities, and what a ward would notice: alarms."""

import numpy as np
from sklearn.linear_model import LogisticRegression

SNOOZE = 6  # hours without a new alarm for the same patient after one rang
EARLY, BEST, LATE = -12, -6, 3  # hours around the onset, from the rules of the challenge


class Order:
    """AUROC and average precision for many weightings of the same scores: sorted only once."""

    def __init__(self, y, score) -> None:
        values, self.group = np.unique(-np.asarray(score, dtype=float), return_inverse=True)
        self.y, self.n = np.asarray(y, dtype=float), len(values)

    def _sums(self, weight):
        w = np.ones(len(self.y)) if weight is None else weight
        yes = np.bincount(self.group, w * self.y, self.n)
        return yes, np.bincount(self.group, w, self.n) - yes

    def auc(self, weight=None) -> float:
        yes, no = self._sums(weight)
        before = np.cumsum(yes) - yes
        return float((no * (before + yes / 2)).sum() / (yes.sum() * no.sum()))

    def precision(self, weight=None) -> float:
        """Average precision."""
        yes, no = self._sums(weight)
        found, all_ = np.cumsum(yes), np.cumsum(yes + no)
        return float((yes * found / np.maximum(all_, 1e-12)).sum() / yes.sum())


def auc(y, score) -> float:
    return Order(y, score).auc()


def log_loss(y, p) -> float:
    y, p = np.asarray(y, dtype=float), np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def curve(y, p, bins: int = 10) -> list[dict]:
    """Calibration: hours sorted into groups of equal size by probability."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    groups = np.array_split(np.argsort(p, kind="stable"), bins)
    return [{"said": float(p[g].mean()), "seen": float(y[g].mean()), "n": len(g)} for g in groups]


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error: the mean gap between the probability and what happened."""
    return float(sum(b["n"] * abs(b["said"] - b["seen"]) for b in curve(y, p, bins)) / len(y))


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def line(y, p) -> tuple[float, float]:
    """Slope and intercept of the truth against the logit of the probability; right is 1 and 0. A
    slope under 1: the probabilities are too extreme."""
    m = LogisticRegression(alpha=0).fit(logit(p)[:, None], y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def redraw(p, slope: float, intercept: float) -> np.ndarray:
    return 1 / (1 + np.exp(-(slope * logit(p) + intercept)))


def net_benefit(y, p, threshold: float) -> float:
    """Per 1,000 hours: hours before sepsis that are flagged, less the false ones at the price that
    the threshold implies."""
    y, flagged = np.asarray(y, dtype=bool), np.asarray(p) >= threshold
    price = threshold / (1 - threshold)
    return float(1000 * ((flagged & y).sum() - price * (flagged & ~y).sum()) / len(y))


def worth(y, at) -> tuple[np.ndarray, np.ndarray]:
    """The points of the challenge for every hour: with an alarm, and without one. at: the row
    number within the patient."""
    y, at = np.asarray(y, dtype=bool), np.asarray(at)
    start = np.flatnonzero(at == 0)
    stay = np.cumsum(at == 0) - 1
    first = np.minimum.reduceat(np.where(y, at, np.iinfo(np.int64).max), start)[stay]
    septic = first < np.iinfo(np.int64).max
    t = np.where(septic, at - (np.where(septic, first, 0) - BEST), 0)  # hours from the onset
    rise, fall = 1 / (BEST - EARLY), -1 / (LATE - BEST)
    loud = np.where(t <= BEST, np.maximum(rise * (t - EARLY), -0.05), fall * (t - LATE))
    quiet = np.where(t <= BEST, 0.0, -2 / (LATE - BEST) * (t - BEST))
    over = t > LATE
    loud = np.where(septic, np.where(over, 0, loud), -0.05)
    return loud, np.where(septic & ~over, quiet, 0.0)


def utility(y, at, flagged, weight=None) -> float:
    """The score of the challenge: 1 is the best possible, 0 is never an alarm."""
    loud, quiet = worth(y, at)
    w = 1 if weight is None else weight
    got = np.where(flagged, loud, quiet) * w
    best = np.maximum(loud, quiet) * w
    nothing = quiet * w
    return float((got.sum() - nothing.sum()) / (best.sum() - nothing.sum()))


def best_threshold(y, at, score) -> float:
    """The cut with the highest score of the challenge."""
    loud, quiet = worth(y, at)
    order = np.argsort(-np.asarray(score), kind="stable")
    gain = np.cumsum((loud - quiet)[order])
    ordered = np.asarray(score)[order]
    last = np.r_[ordered[1:] != ordered[:-1], True]  # equal scores ring together
    gain[~last] = -np.inf
    return float(ordered[np.argmax(gain)])


def alarms(at, flagged, snooze: int = SNOOZE) -> np.ndarray:
    """The hours at which an alarm really rings: not again within `snooze` hours."""
    rings, quiet_until = np.zeros(len(at), dtype=bool), 0
    for i in np.flatnonzero(np.asarray(flagged) | (np.asarray(at) == 0)):
        if at[i] == 0:
            quiet_until = 0
        if flagged[i] and at[i] >= quiet_until:
            rings[i], quiet_until = True, at[i] + snooze
    return rings


def ward(y, at, flagged) -> dict:
    """What the staff would notice. An alarm is right from 12 hours before the onset to 3 after it;
    every other alarm is false."""
    y, at, rings = np.asarray(y, dtype=bool), np.asarray(at), alarms(at, flagged)
    start = np.flatnonzero(at == 0)
    stay = np.cumsum(at == 0) - 1
    big = np.iinfo(np.int64).max
    first = np.minimum.reduceat(np.where(y, at, big), start)
    onset = np.where(first < big, first - BEST, big)
    t = at - np.where(onset < big, onset, 0)[stay]
    septic = (onset < big)[stay]
    right = rings & septic & (t >= EARLY) & (t <= LATE)
    caught = np.flatnonzero(np.bincount(stay[right], minlength=len(start)))
    before = [-t[right & (stay == s)].min() for s in caught] if len(caught) < 5000 else []
    days = len(at) / 24
    return {
        "patients": len(start),
        "with sepsis": int((onset < big).sum()),
        "caught": len(caught),
        "alarms": int(rings.sum()),
        "false alarms": int((rings & ~right).sum()),
        "alarms per 100 patient days": float(rings.sum() / days * 100),
        "false alarms per caught patient": float((rings & ~right).sum() / max(len(caught), 1)),
        "hours before the onset, median": float(np.median(before)) if len(before) else None,
        "patients without sepsis and with an alarm": float(
            np.bincount(stay[rings & ~septic], minlength=len(start)).astype(bool).sum()
            / (onset == big).sum()
        ),
    }
