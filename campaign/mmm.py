"""A small marketing mix model: carryover, diminishing returns, region and week effects, non-negative media effects.

It learns from how spend differs between regions in the same week, which removes season, national promotions and events.
It can be pinned to a holdout result, so the randomised evidence overrides the past data for that channel."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

from campaign.data import adstock, response

DECAYS = (0.0, 0.2, 0.4, 0.6)
HALF_MULTIPLES = (0.5, 1.0, 2.0)
DRAWS = 300


@dataclass
class Model:
    decay: dict
    half: dict
    beta: dict                 # weekly sales at full response, per region of average size
    draws: dict                # channel -> array of plausible betas
    roi: dict                  # channel -> (estimate, low, high), the range in which 8 of 10 results would fall
    size: np.ndarray
    pinned: str | None = None


def _within(a: np.ndarray) -> np.ndarray:
    """Remove each region's average and each week's average, so only differences between regions in a week remain."""
    return a - a.mean(axis=1, keepdims=True) - a.mean(axis=0, keepdims=True) + a.mean()


def _solve(grams: np.ndarray, xtys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact non-negative least squares for many small problems at once: every set of variables held at zero is tried.

    Returns the best coefficients of each problem and how much of the variation they explain."""
    problems, n = xtys.shape
    best, won = np.zeros((problems, n)), np.zeros(problems)
    for size in range(1, n + 1):
        for keep in combinations(range(n), size):
            idx = np.array(keep)
            g, v = grams[:, idx][:, :, idx], xtys[:, idx]
            lift = 1e-10 * np.maximum(np.einsum("mii->m", g), 1e-30)[:, None, None] * np.eye(size)       # keeps a variable that never moves from stopping everything
            b = np.linalg.solve(g + lift, v[:, :, None])[:, :, 0]
            explained = (b * v).sum(axis=1)
            better = (b >= 0).all(axis=1) & (explained > won)
            best[better], won[better] = 0.0, explained[better]
            best[np.ix_(better, idx)] = b[better]
    return best, won


def _search(gram: np.ndarray, xty: np.ndarray, channels: int, options: int) -> list[int]:
    """The carryover and curve of each channel that fit best. Up to four channels are tried in full, more of them one channel at a time from several starts."""
    def scores(picks: np.ndarray) -> np.ndarray:
        at = picks + options * np.arange(channels)
        return _solve(gram[at[:, :, None], at[:, None, :]], xty[at])[1]
    if channels <= 4:
        picks = np.array(list(product(range(options), repeat=channels)))
        return picks[int(scores(picks).argmax())].tolist()
    best, most = None, -1.0
    for start in (4, 1, 7):
        pick, value = np.full(channels, start), -1.0
        while True:
            before = value
            for i in range(channels):
                tried = np.repeat(pick[None], options, axis=0)
                tried[:, i] = np.arange(options)
                found = scores(tried)
                pick, value = tried[int(found.argmax())], float(found.max())
            if value <= before * (1 + 1e-12) + 1e-9:
                break
        if value > most:
            best, most = pick.tolist(), value
    return best


def fit(panel: dict, pin: tuple[str, float, float] | None = None, skip: tuple[int, int] | None = None, seed: int = 0) -> Model:
    """`pin` is (channel, roi, standard error) from a holdout test. `skip` leaves out the weeks from and up to these numbers."""
    names = list(panel["spend"])
    weeks = np.ones(panel["sales"].shape[1], dtype=bool)
    if skip:
        weeks[skip[0]:skip[1]] = False
    sales = panel["sales"][:, weeks]
    regions = len(sales)
    size = sales.mean(axis=1) / sales.mean()
    settings = list(product(DECAYS, HALF_MULTIPLES))
    promo = _within(panel["promo"][:, weeks]) if panel.get("promo") is not None else None
    if promo is not None and (promo ** 2).sum() < 1e-9:             # the same everywhere, so comparing regions in a week removes it already
        promo = None

    def flat(a: np.ndarray) -> np.ndarray:
        """Differences between regions in a week, without the effect of local promotions."""
        a = _within(a)
        return (a - promo * float((a * promo).sum() / (promo ** 2).sum()) if promo is not None else a)

    y = flat(sales / size[:, None])
    curves, means = [], {}
    for c in names:
        x = panel["spend"][c] / size[:, None]                        # carryover needs every week, also those left out
        means[c] = float(x[:, weeks].mean())
        curves += [response(adstock(x, decay), 1.0, means[c] * m)[:, weeks] for decay, m in settings]
    X = np.stack([flat(z) for z in curves], axis=2)                  # regions, weeks, every channel with every setting
    grams, xtys = np.einsum("rti,rtj->rij", X, X, optimize=True), np.einsum("rti,rt->ri", X, y, optimize=True)
    pick = _search(grams.sum(axis=0), xtys.sum(axis=0), len(names), len(settings))
    p = names.index(pin[0]) if pin else None
    if pin:
        # Past data misjudged how much this channel brings, so its curve from past data cannot be trusted either. The middle one is taken, and the decision treats it as uncertain.
        pick[p] = settings.index((settings[pick[p]][0], 1.0))
    at = [i * len(settings) + o for i, o in enumerate(pick)]
    grams, xtys = grams[:, at][:, :, at], xtys[:, at]

    # dollars of sales per dollar of spend, for one unit of beta
    unit_roi = np.array([(curves[k] * size[:, None]).sum() / panel["spend"][c][:, weeks].sum() for c, k in zip(names, at)])
    free = [i for i in range(len(names)) if i != p]

    def solve(g, v, held):
        """`held` is the coefficient of the tested channel in each problem."""
        out = np.zeros((len(v), len(names)))
        if p is not None:
            out[:, p] = held
            v = v - g[:, :, p] * held[:, None]
        out[:, free] = _solve(g[:, free][:, :, free], v[:, free])[0]
        return out

    rng = np.random.default_rng(seed)
    who = rng.integers(0, regions, (DRAWS, regions))                 # resample whole regions
    held = np.maximum(rng.normal(pin[1], pin[2], DRAWS), 0) / unit_roi[p] if pin else None
    beta = solve(grams.sum(axis=0)[None], xtys.sum(axis=0)[None], np.array([max(pin[1], 0) / unit_roi[p]]) if pin else None)[0]
    draws = solve(np.stack([grams[w].sum(axis=0) for w in who]), np.stack([xtys[w].sum(axis=0) for w in who]), held)
    roi = {c: (float(beta[i] * unit_roi[i]), *(float(q) for q in np.quantile(draws[:, i] * unit_roi[i], (0.10, 0.90)))) for i, c in enumerate(names)}
    return Model({c: settings[o][0] for c, o in zip(names, pick)}, {c: means[c] * settings[o][1] for c, o in zip(names, pick)},
                 dict(zip(names, map(float, beta))), {c: draws[:, i] for i, c in enumerate(names)}, roi, size, pin[0] if pin else None)
