"""The budget decision, built from this run's test and model. Figures marked as starting assumptions are yours to replace."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from campaign.budget import HORIZON
from campaign.data import response
from campaign.decide import Choice, Decision, Input, Test, money
from campaign.intake import listed
from campaign.pipeline import Analysis, change

SETUP = 25_000.0                    # new bookings and new ads for any budget change
MARGIN, REPEAT = 0.45, 1.4


def _curve(spend, current, half, level, bend):
    """Weekly sales at `spend`, worth `level` at the current spend. `bend` above 1 means returns fade faster."""
    return level * (1 - np.exp(-bend * spend / half)) / (1 - np.exp(-bend * current / half))


def build(a: Analysis, own: dict | None = None) -> Decision:
    """`own` is the weekly spend set on the tab “Try a mix”."""
    now, plan, model, test, tested = a.plan.current, a.plan.proposed, a.calibrated, a.test, a.test.channel
    live = [c for c in now if now[c] > 0]
    units, key = float(model.size.sum()), lambda c: "roi_" + c
    roi = {c: model.roi[c][0] for c in live}

    def level(d, c):               # weekly sales the channel drives now, at the return being tried
        usual = float(response(now[c], model.beta[c], model.half[c]))
        return getattr(d, key(c)) * (usual / roi[c] if roi[c] > 0 else now[c])

    def sales(d, spend):
        return units * sum(_curve(spend[c], now[c], model.half[c], level(d, c), d.fade if c == tested else d.bend) - level(d, c) for c in live)

    added = lambda spend: units * sum(spend[c] - now[c] for c in live)
    usual = SimpleNamespace(**{key(c): x for c, x in roi.items()}, bend=1.0, fade=1.0)

    def choice(name, title, spend):
        breaks = "It spends more in total" if added(spend) > 0.01 * units * sum(now.values()) else "Sales would fall" if sales(usual, spend) < -1 else ""
        return Choice(name, title, lambda d: HORIZON * (sales(d, spend) * d.margin * d.repeat - added(spend)) - SETUP, SETUP, 28, "Within a week", breaks)

    # past data alone missed the tested channel by this factor, so an untested channel may be just as far off, in the same direction
    past, truth = a.history_only.roi[tested][0], test.roi
    factor = min(4.0, max(0.25, past / truth)) if truth > 0 and past > 0 else 4.0
    word = f"Past data only, which put {tested} {abs(past / truth - 1):.0%} too {'high' if factor > 1 else 'low'}" if truth > 0 else f"Past data only, and the test found nothing for {tested}"
    inputs = []
    for c in live:
        mid, low, high = model.roi[c]
        if c == tested:
            inputs.append(Input(key(c), f"Sales per $1 of {c}", max(0.0, low), mid, high, "cents", f"Holdout test, {test.pairs} pairs of regions, {test.cut.length} weeks", 3))
        else:
            inputs.append(Input(key(c), f"Sales per $1 of {c}", max(0.0, min(low, mid / factor)), mid, max(high, mid / factor), "cents", word, 1))
    if tested in live:             # the test says what the channel brings on average, not what its next dollar brings
        inputs.append(Input("fade", f"How fast returns fade for {tested}", 0.5, 1.0, 2.0, "times", "Middle curve: the test cannot show it, and past data misjudged this channel", 1, 0.2))
    inputs += [Input("bend", "How fast returns fade for the others", 0.6, 1.0, 1.7, "times", "Curves from past data, rarely certain", 1, 0.2),
               Input("margin", "Profit in each $1 of sales", 0.42, MARGIN, 0.48, "share", ceiling=1.0),
               Input("repeat", "Value of later orders", 1.0, REPEAT, 1.8, "times", floor=1.0)]

    choices = [Choice("keep", "Keep today's budget", lambda d: 0.0)]
    if change(a, plan):
        half = {c: (now[c] + plan[c]) / 2 for c in now}
        choices += [choice("full", f"Full shift: {change(a, plan)}", plan), choice("half", f"Half the shift: {change(a, half)}", half)]
    if own and change(a, own) and change(a, own) != change(a, plan):
        choices.append(choice("own", f"Your mix: {change(a, own)}", own))
    if tested in live:
        choices.append(choice("cut", f"Cut {tested} 30% and keep the money", {**now, tested: 0.7 * now[tested]}))

    others = [c for c in live if c != tested]
    tests = [Test(key(c), f"Switch {c} off in a quarter of regions for 4 weeks", 4 * 0.25 * units * now[c] * max(0.0, roi[c] * MARGIN * REPEAT - 1) + 10_000, 28) for c in others]     # the profit those sales would have made
    if tested in live:
        tests.append(Test("fade", f"Run three levels of {tested} in matched regions", 40_000, 42))
    tests += [Test("bend", "Run three spending levels of the others in matched regions", 60_000, 42), Test("repeat", "Follow new customers' later orders", 8_000, 5)]
    caution = []
    if not test.detected:
        caution.append(f"The test did not find an effect of {tested}: its range includes zero. Repeat it with more regions or more weeks.")
    if not test.placebo_ok:
        caution.append(f"The same method also finds a difference in the weeks before the test, when nothing was switched off. Something else may set the regions apart.")
    if len(test.left_out) > 0.2 * test.designed:
        caution.append(f"{len(test.left_out)} of {test.designed} pairs of regions could not be used, because a region had closed, opened or sent odd sales.")
    if test.cut.also:
        caution.append(f"In the same weeks the test regions also cut {listed(list(test.cut.also))}, so the test cannot tell them apart.")
    if test.cut.length < 4:
        caution.append(f"The test ran for only {test.cut.length} weeks. Sales that ads bring later are missed.")
    return Decision(
        "spend", f"Where should the next {HORIZON} weeks of media budget go?", "Head of Marketing", "Before the next media booking",
        f"over {HORIZON} weeks", "Most profit from the same budget, without losing sales", inputs, choices, tests,
        scenarios=[(f"Results for {c} were overstated", {key(c): -1.8}) for c in others[:3]]
        + [("Returns fade faster than the model says", {"bend": 1.8, "fade": 1.8}), ("Demand is strong everywhere", {key(c): 1.3 for c in live})],
        levers=[f"{c.capitalize()} budget" for c in now], changes=["Visits from each channel", "Orders, with fading returns"],
        outcome="Profit after media cost", outside=["Rival bids", "season", "ad platform changes"],
        rules=[f"No channel moves more than {a.plan.limit:.0%} in the suggested plan", "The total budget does not grow", "Expected sales do not fall"],
        side_effects=["One channel's ads also help the others, so credit is shared.", f"Setting up a change costs about {money(SETUP)}."],
        watch=["Weekly sales by channel", "Sales in regions that kept the old budget"], caution=caution)
