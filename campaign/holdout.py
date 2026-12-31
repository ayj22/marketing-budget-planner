"""Finds and reads a regional holdout test: one group of regions stopped spending on a channel for some weeks."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from campaign.data import closed
from campaign.decide import FROM_90
from campaign.intake import DataError, listed

# two-sided 90% Student t values for 1 to 30 degrees of freedom
T90 = (6.314, 2.920, 2.353, 2.132, 2.015, 1.943, 1.895, 1.860, 1.833, 1.812, 1.796, 1.782, 1.771, 1.761, 1.753,
       1.746, 1.740, 1.734, 1.729, 1.725, 1.721, 1.717, 1.714, 1.711, 1.708, 1.706, 1.703, 1.701, 1.699, 1.697)
SHORTEST, BEFORE, USUAL, LEAST_PAIRS = 3, 20, 26, 5       # weeks a test lasts at least, weeks needed before it, weeks that show what is usual


@dataclass(frozen=True)
class Cut:
    """A channel that the test regions switched off, or cut by more than half."""
    channel: str
    start: int
    length: int
    also: tuple = ()           # other channels cut in the same weeks


@dataclass
class Readout:
    cut: Cut
    when: str                  # the weeks of the test, in words
    roi: float                 # sales lost per dollar not spent
    low: float                 # 90% interval
    high: float
    se: float
    lost_sales: float
    spend_removed: float
    pairs: int
    placebo: tuple | None      # the same method on the weeks before the test, when nothing changed: (estimate, low, high)
    left_out: list = field(default_factory=list)      # why pairs were not used
    designed: int = 0          # pairs before any was left out
    first: int = 0             # the first week of the two lines below
    lines: tuple = ()          # average sales of the test and the control regions, 100 = usual, for the weeks before and during the test

    @property
    def channel(self) -> str:
        return self.cut.channel

    @property
    def detected(self) -> bool:
        return self.low > 0

    @property
    def placebo_ok(self) -> bool:
        return self.placebo is None or self.placebo[1] <= 0 <= self.placebo[2]

    @property
    def likely(self) -> tuple[float, float, float]:
        """The estimate and the range in which 8 of 10 results would fall."""
        return self.roi, self.roi - FROM_90 * (self.roi - self.low), self.roi + FROM_90 * (self.high - self.roi)


def cuts(panel: dict) -> list[Cut]:
    """Finds the tests from the spend alone: the longest run of weeks in which the test regions spent less than half of their usual share."""
    test, found = panel["test"], []
    for channel, spend in panel["spend"].items():
        ours, theirs = spend[test].sum(axis=0), spend[~test].sum(axis=0)
        running = theirs > 0.05 * np.median(theirs[theirs > 0]) if (theirs > 0).any() else np.zeros(len(theirs), dtype=bool)
        if not running.any():
            continue
        share = np.divide(ours, theirs, out=np.full(len(ours), np.nan), where=running)
        usual = np.nanmedian(share)
        runs, start = [], None
        for t in range(len(share) + 1):
            off = t < len(share) and (np.isnan(share[t]) if start is not None else False) or (t < len(share) and share[t] < 0.5 * usual)
            if off and start is None:
                start = t
            elif not off and start is not None:
                runs.append((start, t - start))
                start = None
        runs = [(s, n) for s, n in runs if n >= SHORTEST and s >= BEFORE]
        if usual > 0 and runs:
            found.append(Cut(channel, *max(runs, key=lambda r: r[1])))
    overlap = lambda a, b: a.start < b.start + b.length and b.start < a.start + a.length
    return [Cut(a.channel, a.start, a.length, tuple(b.channel for b in found if b is not a and overlap(a, b))) for a in sorted(found, key=lambda a: -a.length)]


def match(level: np.ndarray, test: np.ndarray) -> list[tuple[int, int]]:
    """(test region, control region) pairs with the closest sales. Both groups are sorted by sales, and the best match keeps their order."""
    order = lambda who: sorted(np.flatnonzero(who), key=lambda i: level[i])
    few, lots = order(test), order(~test)
    turned = len(few) > len(lots)
    if turned:
        few, lots = lots, few
    size = np.log(np.maximum(level, 1e-9))
    cost = np.full((len(few) + 1, len(lots) + 1), np.inf)
    cost[0] = 0
    for i, a in enumerate(few):
        for j, b in enumerate(lots):
            cost[i + 1, j + 1] = min(cost[i + 1, j], cost[i, j] + abs(size[a] - size[b]))
    pairs, i, j = [], len(few), len(lots)
    while i:
        if cost[i, j] == cost[i, j - 1]:
            j -= 1
        else:
            pairs.append((few[i - 1], lots[j - 1]))
            i, j = i - 1, j - 1
    return [(b, a) if turned else (a, b) for a, b in reversed(pairs)]


def _lost(sales: np.ndarray, pairs: list, before: slice, during: slice) -> np.ndarray:
    """Sales each test region lost, compared with how its partner moved."""
    weeks = during.stop - during.start
    return np.array([(sales[c, during].mean() / sales[c, before].mean() - sales[t, during].mean() / sales[t, before].mean()) * sales[t, before].mean() * weeks for t, c in pairs])


def read(panel: dict, cut: Cut) -> Readout:
    sales, spend, test, names, weeks = panel["sales"], panel["spend"][cut.channel], panel["test"], panel["regions"], panel["weeks"]
    before, during = slice(max(0, cut.start - USUAL), cut.start), slice(cut.start, cut.start + cut.length)
    window = slice(before.start, during.stop)
    shut = closed(sales[:, window])
    level = np.array([row[~off].mean() if (~off).any() else 0.0 for row, off in zip(sales[:, window], shut)])
    designed = match(level, test)
    pairs, left_out = [], []
    for t, c in designed:
        bad = next((r for r in (t, c) if shut[r].any()), None)
        if bad is None:
            pairs.append((t, c))
            continue
        at = np.flatnonzero(shut[bad]) + window.start
        span = weeks[at[0]] if at[0] == at[-1] else f"{weeks[at[0]]} to {weeks[at[-1]]}"
        what = "had almost no sales" if sales[bad, at[0]] < np.median(sales[bad, window]) or not np.median(sales[bad, window]) else "had sales more than five times as high as usual"
        left_out.append(f"{names[bad]} {what} in {span}, so it and its partner {names[c if bad == t else t]} are not used in the test")
    if len(pairs) < LEAST_PAIRS:
        raise DataError(f"Only {len(pairs)} pairs of regions can be compared, and at least {LEAST_PAIRS} are needed. {listed(left_out, 3)}.")
    lost = _lost(sales, pairs, before, during)
    # what a test region would have spent: its own usual share of its partner's spend
    removed = np.array([spend[t, before].sum() / spend[c, before].sum() * spend[c, during].sum() - spend[t, during].sum() if spend[c, before].sum() > 0 else 0.0 for t, c in pairs])
    total = removed.sum()
    if total <= 0:
        raise DataError(f"The test regions did not cut their {cut.channel} spend, so there is nothing to read.")
    n, roi = len(pairs), lost.sum() / total
    t = T90[n - 2] if n - 2 < len(T90) else 1.645
    se = float((lost - roi * removed).std(ddof=1) * np.sqrt(n) / total)                     # a ratio over pairs
    placebo, earlier = None, cut.start - cut.length
    if earlier >= 8:                                                                        # the weeks just before, when nothing was switched off
        diff = _lost(sales, pairs, slice(max(0, earlier - USUAL), earlier), slice(earlier, cut.start))
        mid, wide = float(diff.sum() / total), t * float(diff.std(ddof=1) * np.sqrt(n) / total)
        placebo = (mid, mid - wide, mid + wide)
    when = f"{weeks[during.start]} to {weeks[during.stop - 1]}"
    line = lambda who: np.mean([100 * sales[i, window] / sales[i, before].mean() for i in who], axis=0)
    return Readout(cut, when, float(roi), float(roi - t * se), float(roi + t * se), se, float(lost.sum()), float(total), n, placebo, left_out, len(designed),
                   window.start, (line([t for t, _ in pairs]), line([c for _, c in pairs])))
