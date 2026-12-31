"""Moves a fixed weekly budget between channels, within a limit on how far any one channel may change."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from campaign.data import response
from campaign.mmm import Model

STEPS = 1000
HORIZON = 8


@dataclass
class Plan:
    current: dict              # weekly spend per region of average size
    proposed: dict
    gain: float                # expected extra sales over the horizon, all regions
    low: float                 # 8 of 10 results would fall between these two
    high: float
    limit: float


def current_spend(panel: dict, model: Model, start: int, weeks: int = 26) -> dict:
    """Usual weekly spend per unit of region size, from the weeks before the test."""
    window = slice(max(0, start - weeks), start)
    return {c: float((x / model.size[:, None])[:, window].mean()) for c, x in panel["spend"].items()}


def gain_of(model: Model, current: dict, spend: dict) -> float:
    """Expected extra sales over the horizon of any mix, against today's."""
    return float(sum(response(spend[c], model.beta[c], model.half[c]) - response(current[c], model.beta[c], model.half[c]) for c in current) * model.size.sum() * HORIZON)


def propose(model: Model, current: dict, limit: float = 0.3) -> Plan:
    if not 0 <= limit < 1:
        raise ValueError("The change limit must be at least 0 and below 1.")
    low, high = {c: x * (1 - limit) for c, x in current.items()}, {c: x * (1 + limit) for c, x in current.items()}
    spend, step = dict(current), sum(current.values()) / STEPS
    value = lambda c, x: float(response(x, model.beta[c], model.half[c]))
    # returns only diminish, so moving money while the best gain beats the smallest loss reaches the best mix
    for _ in range(STEPS * len(current)):
        gains = {c: value(c, spend[c] + step) - value(c, spend[c]) for c in current if spend[c] + step <= high[c] + 1e-9}
        losses = {c: value(c, spend[c]) - value(c, spend[c] - step) for c in current if spend[c] - step >= low[c] - 1e-9}
        pairs = [(gains[a] - losses[b], a, b) for a in gains for b in losses if a != b]
        if not pairs or max(pairs)[0] <= 1e-9:
            break
        _, to, source = max(pairs)
        spend[to] += step
        spend[source] -= step
    draws = sum(response(spend[c], model.draws[c], model.half[c]) - response(current[c], model.draws[c], model.half[c]) for c in current) * model.size.sum() * HORIZON
    return Plan(current, spend, gain_of(model, current, spend), *(float(q) for q in np.quantile(draws, (0.10, 0.90))), limit)
