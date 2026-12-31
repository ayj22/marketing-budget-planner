"""Reading any file with a test in it, finding and reading the test, the mix model and the plan."""
import numpy as np
import pandas as pd
import pytest

from campaign import budget, data, holdout, mmm, pipeline
from campaign.data import CHANNELS, TESTED, adstock, clean, generate, panel
from campaign.intake import DataError


@pytest.fixture(scope="module")
def world():
    return generate(7)


@pytest.fixture(scope="module")
def analysis(world):
    return pipeline.run(world.frame)


def region(world, group="test", n=0):
    return sorted(world.frame.loc[world.frame["test_group"] == group, "region"].unique())[n]


def shut(frame, name, weeks):
    return frame.assign(sales=frame["sales"].where(~((frame["region"] == name) & weeks), 0.0))


def shorter(length, start=None):
    """The same world with a test of another length, or in the middle of the history."""
    d = generate(7)
    spend = {c: x.copy() for c, x in d.spend.items()}
    spend[TESTED][d.test_regions, data.WEEKS - data.TEST_WEEKS:] = d.planned_off
    start = data.WEEKS - length if start is None else start
    spend[TESTED][d.test_regions, start:start + length] = 0
    return d.frame.assign(sales=(d.other_sales + d.media_sales(spend)).ravel(), spend_search=spend[TESTED].ravel())


def test_the_sample_is_clean_and_repeatable(world):
    assert not clean(world.frame).remarks and world.frame.equals(generate(7).frame)


@pytest.mark.parametrize("damage, said", [
    (lambda f: f.drop(columns="sales"), "Missing columns: sales"), (lambda f: f.drop(columns="week"), "Missing columns: week"), (lambda f: f.assign(sales=-1.0), "sales.*below zero"), (lambda f: f.assign(sales=float("inf")), "sales.*not a number"),
    (lambda f: f.assign(spend_search="n/a"), "spend_search.*not a number"), (lambda f: f.assign(test_group="maybe"), "test_group.*test, control"), (lambda f: f.assign(test_group="control"), "At least 5 test regions"),
    (lambda f: f.assign(test_group=["test" if i % 2 else "control" for i in range(len(f))]), "In both groups"), (lambda f: f[f["week"] < 30], "At least 40 weeks"), (lambda f: f[f["week"] != 50], "Send every week"),
    (lambda f: f.drop(columns=["spend_social", "spend_video"]), "At least two channels"), (lambda f: f.assign(spend_search=5_000.0), "No test was found"), (lambda f: pd.concat([f, f.assign(sales=1.0)]), "different values")])
def test_what_is_wrong_is_said(world, damage, said):
    with pytest.raises(DataError, match=said):
        pipeline.run(damage(world.frame))


def test_money_words_and_a_file_sent_twice_are_understood(world, analysis):
    f = world.frame
    odd = pd.concat([f, f]).assign(sales=lambda x: x["sales"].map("${:,.2f}".format), promo=lambda x: x["promo"].map({1: "Yes", 0: "no"}), test_group=lambda x: x["test_group"].str.upper()).rename(columns={"sales": "Revenue", "spend_search": "Search Spend"})
    again = pipeline.run(odd)
    assert again.plan.gain == pytest.approx(analysis.plan.gain) and "more than once" in again.remarks[0]


def test_dates_and_daily_rows_give_the_same_answer(world, analysis):
    f = world.frame
    start = pd.Timestamp("2024-01-01") + pd.to_timedelta(7 * f["week"], unit="D")
    weekly = pipeline.run(f.assign(date=start.dt.strftime("%Y-%m-%d")).drop(columns="week"))
    assert weekly.test.roi == pytest.approx(analysis.test.roi) and weekly.test.when == "Nov 3, 2025 to Dec 22, 2025"
    money = ["sales", "spend_search", "spend_social", "spend_video"]
    daily = pd.concat([f.assign(date=(start + pd.Timedelta(days=d)).dt.strftime("%Y-%m-%d"), **{c: f[c] / 7 for c in money}).drop(columns="week") for d in range(7)])
    extra = daily[daily["date"] == daily["date"].min()].assign(date="2025-12-29")                   # one day of a week that has only begun
    r = pipeline.run(pd.concat([daily, extra]))
    assert r.test.roi == pytest.approx(analysis.test.roi, rel=1e-6) and "1 incomplete week at the edges was left out" in r.remarks[0]


@pytest.mark.parametrize("length, start", [(4, None), (6, None), (12, None), (8, 60)])
def test_the_weeks_of_the_test_are_found_from_the_spend(length, start):
    r = pipeline.run(shorter(length, start)).test
    assert (r.channel, r.cut.length, r.cut.start) == (TESTED, length, data.WEEKS - length if start is None else start)
    assert 0.6 < r.roi < 2.4


def test_the_test_is_close_to_the_truth(world, analysis):
    assert analysis.test.low <= world.true_test_roi() <= analysis.test.high and analysis.test.detected


@pytest.mark.parametrize("group", ["test", "control"])
def test_a_region_that_closed_during_the_test_is_left_out(world, analysis, group):
    f, name = world.frame, region(world, group)
    r = pipeline.run(shut(f, name, f["week"] >= 96))
    assert r.test.pairs == 19 and f"{name} had almost no sales in week 96 to week 103" in r.test.left_out[0]
    assert r.test.roi == pytest.approx(analysis.test.roi, rel=0.25) and r.plan.gain == pytest.approx(analysis.plan.gain, rel=0.6)
    assert any("Not used by the mix model" in x and name in x for x in r.remarks)


def test_a_region_that_opened_with_the_test_is_left_out(world):
    f, name = world.frame, region(world)
    r = pipeline.run(shut(f, name, f["week"] < 96))
    assert np.isfinite(r.test.roi) and r.test.pairs == 19 and name in r.test.left_out[0]


def test_a_region_with_missing_weeks_is_left_out_with_a_remark(world):
    f, name = world.frame, region(world)
    r = pipeline.run(f[~((f["region"] == name) & (f["week"] == 40))])
    assert any("rows are missing for some weeks: " + name in x for x in r.remarks) and r.test.pairs == 19


def test_pairs_are_the_closest_ones_also_when_the_groups_differ_in_size():
    level, test = np.array([10, 50, 100, 11, 52, 98, 500.0]), np.array([True, True, True, False, False, False, False])
    assert holdout.match(level, test) == [(0, 3), (1, 4), (2, 5)] and holdout.match(level, ~test) == [(3, 0), (4, 1), (5, 2)]


def test_every_channel_in_the_file_is_used_and_one_without_spend_is_left_out(world):
    rng = np.random.default_rng(1)
    f = world.frame.assign(spend_radio=lambda x: rng.uniform(100, 3000, len(x)), spend_paid_email=lambda x: rng.uniform(100, 3000, len(x)), spend_print=0.0)
    r = pipeline.run(f)
    assert r.channels == ["search", "social", "video", "radio", "paid email"] and any("no spend: print" in x for x in r.remarks)
    assert sum(r.plan.proposed.values()) == pytest.approx(sum(r.plan.current.values()))


def test_two_channels_cut_together_are_noticed(world):
    f = world.frame
    off = (f["test_group"] == "test") & (f["week"] >= 96)
    assert pipeline.run(f.assign(spend_social=f["spend_social"].where(~off, 0.0))).test.cut.also == ("social",)


def test_adstock_keeps_units_and_carries_over():
    assert np.allclose(adstock(np.full(5, 10.0), 0.4), 10) and adstock(np.array([10.0, 0.0]), 0.4)[1] == pytest.approx(4)


def test_the_small_solver_is_exact():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 40, 4))
    y = np.einsum("mij,j->mi", x, [2.0, 0.0, 1.0, -3.0]) + rng.normal(size=(5, 40))
    b, _ = mmm._solve(np.einsum("mij,mik->mjk", x, x), np.einsum("mij,mi->mj", x, y))
    for i in range(5):                                             # no small step from the answer makes the fit better
        loss = lambda v: ((y[i] - x[i] @ v) ** 2).sum()
        assert (b[i] >= 0).all() and all(loss(b[i]) <= loss(np.maximum(b[i] + step, 0)) + 1e-9 for step in rng.normal(0, 0.01, (200, 4)))


def test_past_data_alone_does_not_see_the_weeks_of_the_test(world, analysis):
    data_ = panel(clean(world.frame).frame)
    other = {**data_, "sales": data_["sales"].copy()}
    other["sales"][:, 96:] *= 3
    assert mmm.fit(other, skip=(96, 104)).beta == pytest.approx(mmm.fit(data_, skip=(96, 104)).beta)


def test_the_test_corrects_the_overstated_channel(world, analysis):
    truth = world.true_average_roi(TESTED)
    error = lambda m: abs(m.roi[TESTED][0] / truth - 1)
    assert error(analysis.calibrated) < 0.2 < error(analysis.history_only)
    assert analysis.calibrated.half[TESTED] == pytest.approx(analysis.plan.current[TESTED], rel=0.2)       # the middle curve, not the one from past data


def test_the_plan_keeps_the_total_and_respects_the_limit(analysis):
    p = analysis.plan
    assert sum(p.proposed.values()) == pytest.approx(sum(p.current.values())) and p.gain >= 0
    assert all(0.7 - 1e-6 <= p.proposed[c] / p.current[c] <= 1.3 + 1e-6 for c in CHANNELS)
    assert budget.propose(analysis.calibrated, p.current, 0).gain == pytest.approx(0)


def test_the_self_check_passes():
    assert pipeline.self_check()[0]
