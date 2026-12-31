"""Runs the whole analysis, and scores it against the truth when the data is generated."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from campaign import budget, holdout, mmm
from campaign.claims import Fact
from campaign.data import TESTED, World, clean, closed, generate, panel, response
from campaign.decide import about
from campaign.intake import DataError, listed

NAME = "Marketing Budget Planner"


@dataclass
class Analysis:
    panel: dict
    cuts: list                 # every test found in the spend
    test: holdout.Readout
    history_only: mmm.Model    # past data alone, without the weeks of the test
    calibrated: mmm.Model
    plan: budget.Plan
    remarks: list = field(default_factory=list)

    @property
    def channels(self) -> list[str]:
        return list(self.plan.current)


def run(frame: pd.DataFrame, limit: float = 0.3, channel: str | None = None) -> Analysis:
    """`channel` picks the test to read when the file holds more than one."""
    done = clean(frame) if "start" not in frame else None
    data, remarks = panel(done.frame if done else frame), list(done.remarks) if done else []
    cuts = holdout.cuts(data)
    if not cuts:
        raise DataError(f"No test was found: in no channel did the test regions spend less than half of their usual share for at least {holdout.SHORTEST} weeks, with {holdout.BEFORE} weeks before it. "
                        "Check the column test_group and the spend in the weeks of the test.")
    test = holdout.read(data, next((c for c in cuts if c.channel == channel), cuts[0]))
    remarks += [x + "." for x in test.left_out]
    shut = closed(data["sales"]).any(axis=1)                          # a region that closed or opened would mislead the model
    if shut.any() and shut.mean() < 0.5:
        data = {**data, "sales": data["sales"][~shut], "test": data["test"][~shut], "spend": {c: x[~shut] for c, x in data["spend"].items()},
                "promo": data["promo"][~shut] if data["promo"] is not None else None, "regions": [r for r, s in zip(data["regions"], shut) if not s]}
        remarks.append(f"Not used by the mix model, because some weeks have almost no sales or far too many: {listed([r for r, s in zip(panel(done.frame if done else frame)['regions'], shut) if s])}.")
    cut = test.cut
    history = mmm.fit(data, skip=(cut.start, cut.start + cut.length))
    calibrated = mmm.fit(data, pin=(cut.channel, test.roi, test.se))
    if test.roi > 0:                                                  # one range for the tested channel, not two
        calibrated.roi[cut.channel] = test.likely
    return Analysis(data, cuts, test, history, calibrated, budget.propose(calibrated, budget.current_spend(data, calibrated, cut.start), limit), remarks)


def cents(x: float) -> str:
    return f"${x:,.2f}"


def change(a: Analysis, spend: dict) -> str:
    """search −30%, social +30%"""
    said = [f"{c} {100 * (spend[c] / x - 1):+.0f}%" for c, x in a.plan.current.items() if x > 0 and abs(spend[c] / x - 1) >= 0.005]
    return ", ".join(said)


def facts(a: Analysis) -> list[Fact]:
    t, p = a.test, a.plan
    mid, low, high = t.likely
    past = a.history_only.roi[t.channel][0]
    out = [Fact(f"The test switched {t.channel} off in {t.pairs} regions for {t.cut.length} weeks and compared them with {t.pairs} similar regions: each $1 of {t.channel} brought {cents(mid)} of sales, likely {cents(low)} to {cents(high)}", t.channel),
           Fact(f"Past data alone puts {t.channel} at {cents(past)} for each $1" + (f", {abs(past / mid - 1):.0%} {'above' if past > mid else 'below'} the test" if mid > 0 else ""), t.channel)]
    for c in a.channels:
        if c != t.channel:
            roi, low, high = a.calibrated.roi[c]
            out.append(Fact(f"Each $1 of {c} brings about {cents(roi)} of sales, likely {cents(low)} to {cents(high)}, from past data only", c))
    moves = change(a, p.proposed)
    out.append(Fact(f"Suggested mix with the same total budget: {moves}. It is expected to add {about(p.gain)} of sales in {budget.HORIZON} weeks, likely {about(p.low)} to {about(p.high)}" if moves
                    else f"No move within the limit of {p.limit:.0%} is expected to add sales"))
    out.append(Fact("The range of the test includes zero, so it did not find an effect" if not t.detected else "The range of the test stays above zero, so the effect is real beyond chance"))
    if t.placebo is not None:
        out.append(Fact("The same method found no difference in the weeks before the test, as it should" if t.placebo_ok else "The same method also found a difference in the weeks before the test, so its result is in doubt"))
    return out


def true_gain(world: World, model: mmm.Model, plan: budget.Plan) -> float:
    """What the plan would really earn. Only possible because the data was generated."""
    # plans are per estimated size unit; convert to the true size unit the world uses
    scale = float(model.size.sum() / world.size.sum())
    weekly = sum(response(plan.proposed[c] * scale, world.beta[c], world.half[c]) - response(plan.current[c] * scale, world.beta[c], world.half[c]) for c in plan.current)
    return float(np.asarray(weekly) * world.size.sum() * budget.HORIZON)


def self_check() -> tuple[bool, str]:
    """New sample data with a known effect: the test must find it, and the plan must really gain sales."""
    world = generate(101)
    a = run(world.frame)
    truth = world.true_test_roi()
    ok = a.test.channel == TESTED and abs(a.test.roi / truth - 1) < 0.35 and true_gain(world, a.calibrated, a.plan) > 0
    return ok, f"The test in the sample found {cents(a.test.roi)} of sales for each $1 of {a.test.channel}, and the truth is {cents(truth)}"
