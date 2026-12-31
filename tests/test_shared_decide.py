"""The decision engine: fair comparison, flip points, what a test is worth, honest labels, and the record of what people decided."""
import pytest

from campaign import decide
from campaign.decide import Choice, Decision, Input, Test as Trial


def example(low=0.0, high=2.0, breaks="", cost=5.0, caution=()):
    """Acting earns 100 for each unit of x and costs 50, so it is worth it above 0.5."""
    return Decision("t", "Act?", "Owner", "Now", "over a month", "Profit", [Input("x", "Units", low, 1.0, high, "decimal", floor=-9)],
                    [Choice("keep", "Wait", lambda d: 0.0), Choice("act", "Act", lambda d: 100 * d.x - 50, 50, 7, "No", breaks)],
                    [Trial("x", "Count the units", cost, 3)], [("Few units", {"x": -2})], rules=["A rule"], watch=["Units"], caution=list(caution))


def test_the_better_choice_wins_and_the_flip_point_is_where_it_should_be():
    x = decide.solve(example())
    assert x.best.choice.key == "act" and x.best.mean == pytest.approx(50, abs=6)
    flip = x.drivers[0].flip
    assert flip.below and flip.other.key == "keep" and 0.35 <= flip.value <= 0.5
    assert not x.scenarios[0].holds and "below" in x.against


def test_results_are_the_same_every_time():
    assert decide.solve(example()).best.mean == decide.solve(example()).best.mean


def test_a_choice_that_breaks_a_rule_is_never_suggested_but_its_cost_is_shown():
    x = decide.solve(example(breaks="Not allowed"))
    assert x.nothing and x.verdict == "Hold" and x.blocked.choice.key == "act"
    with pytest.raises(ValueError, match="breaks a rule"):
        decide.record(x, "act", "Sam", "because")


def test_a_test_is_advised_only_when_it_can_pay_for_itself():
    assert decide.solve(example()).verdict == "Test first"
    assert decide.solve(example(cost=500)).test is None
    sure = decide.solve(example(low=0.95, high=1.05))
    assert sure.test is None and sure.drivers[0].worth == 0 and sure.verdict == "Act now"


def test_open_points_in_the_data_never_give_act_now():
    x = decide.solve(example(low=0.95, high=1.05, caution=["The file covers one day"]))
    assert x.verdict == "Check first" and "cannot support a firm answer yet" in x.why
    assert "- The file covers one day" in decide.memo(x)
    with pytest.raises(ValueError, match="open points"):
        decide.record(x, "act", "Sam", "")
    assert decide.record(x, "act", "Sam", "The shop closes tomorrow")["verdict"] == "Check first"


def test_the_label_is_always_explained():
    assert "75% is needed" in decide.solve(example(low=0.95, high=1.05)).why
    assert decide.solve(example()).why == "Why not “Act now”: a small test is worth more than it costs; it comes out ahead in only 74% of futures, and 75% is needed; it stays the best in 0 of 1 events tried, and half is needed."
    assert "changing nothing" in decide.solve(example(breaks="Not allowed")).why


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_figures_that_are_not_numbers_stop_the_decision(value):
    with pytest.raises(decide.NoAnswer, match="Units"):
        decide.solve(example(high=value))


def test_a_test_result_narrows_the_range_and_a_guess_does_not():
    i = example().inputs[0]
    guess, result = decide.moved(i, 1.5), decide.tested(i, 1.5)
    assert guess.high - guess.low == pytest.approx(2) and result.high - result.low == pytest.approx(0.5)
    assert guess.strength == i.strength and result.strength == 3
    capped = decide.moved(Input("s", "Share", 0.1, 0.5, 0.9, "share", ceiling=1.0), 7)
    assert capped.mid == 1.0 and capped.high == 1.0


def test_judging_by_the_bad_case_is_more_careful():
    assert decide.solve(example()).best.choice.key == "act"
    assert decide.solve(example(), safe=True).best.choice.key == "keep"


def test_a_share_from_few_cases_is_never_treated_as_certain():
    low, mid, high = decide.share_range(0, 5)
    assert low == mid == 0 and high > 0.1
    assert decide.share_range(0, 0) == (0.0, 0.5, 1.0)


def test_a_decision_needs_a_choice_a_name_and_a_reason_to_differ():
    x = decide.solve(example())
    for key, who, why in ((None, "Sam", ""), ("act", " ", ""), ("keep", "Sam", " ")):
        with pytest.raises(ValueError):
            decide.record(x, key, who, why)
    assert decide.record(x, "act", "Sam", "")["followed"] and not decide.record(x, "keep", "Sam", "no staff")["followed"]


def test_real_results_are_kept_with_the_forecast_and_a_damaged_line_is_skipped(tmp_path):
    log, x = tmp_path / "log" / "choices.jsonl", decide.solve(example())
    assert decide.read(log) == []
    first, second = decide.record(x, "act", "Sam", ""), decide.record(x, "act", "Lee", "")
    for entry in (first, second, decide.outcome(first, 40)):
        decide.append(log, entry)
    log.write_text(log.read_text() + '{"id": "half')
    past = decide.history(decide.read(log))
    assert [p["who"] for p in past] == ["Lee", "Sam"] and [p["result"] for p in past] == [None, 40.0]


def test_the_memo_says_what_was_suggested_and_why_not():
    text = decide.memo(decide.solve(example()))
    assert "**Test first: Act**" in text and "Strongest reason not to" in text and "- A rule" in text


def test_figures_are_easy_to_read_and_never_look_more_exact_than_they_are():
    assert [decide.money(v) for v in (0, -0.2, -1500, 1_234_567)] == ["$0", "$0", "-$1,500", "$1.23M"]
    assert [decide.about(v) for v in (46_917, -2_163, 87, 1_234_567)] == ["$46,900", "-$2,160", "$87", "$1.23M"]
    assert [decide.chance(p) for p in (0, 0.5, 1)] == ["under 1%", "50%", "over 99%"]
