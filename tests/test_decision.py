"""The budget decision must agree with the model and plan it is built from, and stay careful when the test is weak."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from campaign import budget, decide, decision, pipeline
from campaign.data import CHANNELS, TESTED, generate


@pytest.fixture(scope="module")
def analysis():
    return pipeline.run(generate(7).frame)


def usual(d):
    return SimpleNamespace(**{i.key: i.mid for i in d.inputs})


def test_the_full_shift_earns_exactly_what_the_plan_predicts(analysis):
    d = decision.build(analysis)
    full = next(c for c in d.choices if c.key == "full")
    assert not d.caution and full.value(usual(d)) == pytest.approx(analysis.plan.gain * 0.45 * 1.4 - decision.SETUP, rel=1e-6)


def test_untested_channels_may_be_as_far_off_as_the_tested_one_was(analysis):
    d = {i.key: i for i in decision.build(analysis).inputs}
    past, truth = analysis.history_only.roi[TESTED][0], analysis.test.roi
    assert d["roi_search"].strength == 3 and d["roi_social"].strength == 1
    assert d["roi_social"].low == pytest.approx(d["roi_social"].mid * truth / past) and d["roi_social"].high == pytest.approx(analysis.calibrated.roi["social"][2])


def test_the_curve_of_the_tested_channel_is_an_open_question(analysis):
    d = decision.build(analysis)
    assert next(i for i in d.inputs if i.key == "fade").strength == 1 and any(t.input == "fade" for t in d.tests)


def test_choices_that_lose_sales_or_overspend_are_not_suggested(analysis):
    d = decision.build(analysis, own={c: x * 1.2 for c, x in analysis.plan.current.items()})
    breaks = {c.key: c.breaks for c in d.choices}
    assert breaks["own"] == "It spends more in total" and breaks["cut"] == "Sales would fall" and not breaks["full"]
    assert decide.solve(d).best.choice.key not in ("own", "cut")


def test_a_frozen_budget_and_a_channel_with_no_effect_still_work(analysis):
    frozen = copy.copy(analysis)
    frozen.plan = budget.propose(analysis.calibrated, analysis.plan.current, 0)
    assert [c.key for c in decision.build(frozen).choices] == ["keep", "cut"]
    dead = copy.deepcopy(analysis)
    dead.calibrated.roi["video"], dead.calibrated.beta["video"] = (0.0, 0.0, 0.0), 0.0
    assert decide.solve(decision.build(dead)).verdict


@pytest.mark.parametrize("damage, said", [
    (lambda f: f.assign(sales=f["sales"].where(~(f["region"].isin(sorted(f.loc[f["test_group"] == "test", "region"].unique())[:6]) & (f["week"] >= 96)), 0.0)), "6 of 20 pairs"),
    (lambda f: f.assign(spend_social=f["spend_social"].where(~((f["test_group"] == "test") & (f["week"] >= 96)), 0.0)), "also cut social"),
    (lambda f: f.assign(sales=f["sales"] * (1 - 0.1 * ((f["test_group"] == "test") & (f["week"] >= 88)))), "weeks before the test"),
    (lambda f: f.assign(sales=f["sales"] * (1 + 0.1 * ((f["test_group"] == "test") & (f["week"] >= 96)))), "did not find an effect")])
def test_a_weak_test_never_says_act_now(damage, said):
    d = decision.build(pipeline.run(damage(generate(7).frame)))
    assert any(said in c for c in d.caution), d.caution
    assert decide.solve(d).verdict == "Check first"


def test_plans_marked_act_now_really_gain():
    """Over histories whose true effects and curves differ. Version 1 said "Act now" for plans that lost sales."""
    acted = []
    for seed in range(100, 130):
        world = generate(seed, vary=True)
        a = pipeline.run(world.frame)
        if decide.solve(decision.build(a)).verdict == "Act now":
            acted.append(pipeline.true_gain(world, a.calibrated, a.plan) > 0)
    assert len(acted) >= 5 and np.mean(acted) == 1
