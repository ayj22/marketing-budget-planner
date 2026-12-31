"""Weekly sales and media data by region: a generator with known true effects, and the reading and checking of a real file."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from campaign.intake import Clean, Column, DataError, listed, many, name_of, rows, tidy

COLUMNS = (
    Column("week", "whole", "Number of the week", needed=False, other=("week_number", "wk")),
    Column("date", "date", "Any day of the week, instead of a week number. Daily rows are added up to weeks", needed=False, other=("week_start", "week_starting", "week_of", "day")),
    Column("region", what="Name or number of the region", other=("geo", "market", "dma", "state")),
    Column("sales", "number", "Sales of the region in that week", other=("revenue", "net_sales")),
    Column("test_group", "choice", "Whether the region had one channel switched off (test) or kept its ads (control)", options=("test", "control"),
           words={"treatment": "test", "treated": "test", "holdout": "test", "off": "test", "untreated": "control", "on": "control"}, other=("group", "cell")),
    Column("promo", "yesno", "Whether a promotion ran there in that week", needed=False, other=("promotion", "on_promo")),
)
SPEND = Column("spend_search, spend_social, …", "number", "Weekly spend of one channel. Each column that starts with spend_ is a channel, and 2 to 6 of them are needed")
AT_LEAST, LEAST_WEEKS, LEAST_REGIONS, MOST_CHANNELS = 400, 40, 5, 6

# how the sample data is made
CHANNELS = ("search", "social", "video")
WEEKS, TEST_WEEKS, REGIONS = 104, 8, 40

# Truth, per week for a region of size 1. The methods never see these.
BASE_SALES = 830_000.0                    # with 40 regions of about 27 stores each: $2.4 billion a year
BASE_SPEND = {"search": 18_000.0, "social": 12_000.0, "video": 10_000.0}
TRUE_ROI = {"search": 1.1, "social": 3.1, "video": 1.8}
DECAY = {"search": 0.2, "social": 0.2, "video": 0.4}
TESTED = "search"
HIDDEN, NOISE = 0.008, 6_600.0          # sales of many stores together vary little from week to week


@dataclass
class World:
    """One generated history, and what is needed to replay it under different spend."""
    frame: pd.DataFrame
    size: np.ndarray          # true region sizes
    spend: dict               # channel -> (regions, weeks)
    other_sales: np.ndarray   # everything except media, (regions, weeks)
    test_regions: list
    decay: dict
    half: dict                # sales grow with 1 - exp(-spend / half), so a small number means returns fade fast
    beta: dict

    def media_sales(self, spend: dict) -> np.ndarray:
        total = 0.0
        for c in CHANNELS:
            total = total + self.size[:, None] * response(adstock(spend[c] / self.size[:, None], self.decay[c]), self.beta[c], self.half[c])
        return total

    def true_test_roi(self) -> float:
        """Sales the switched-off spend would have earned, per dollar, in the test regions."""
        would_be = {c: self.spend[c].copy() for c in CHANNELS}
        t = slice(WEEKS - TEST_WEEKS, WEEKS)
        rows = self.test_regions
        planned = self.spend[TESTED].copy()
        planned[rows, t] = self.planned_off
        would_be[TESTED] = planned
        lost = (self.media_sales(would_be) - self.media_sales(self.spend))[rows, t].sum()
        return float(lost / self.planned_off.sum())

    def true_average_roi(self, channel: str) -> float:
        without = dict(self.spend)
        without[channel] = np.zeros_like(self.spend[channel])
        gained = (self.media_sales(self.spend) - self.media_sales(without)).sum()
        return float(gained / self.spend[channel].sum())

    planned_off: np.ndarray = None


def adstock(x: np.ndarray, decay: float) -> np.ndarray:
    """Carry part of each week's spend into the next, keeping the units of weekly spend. Time is the last axis."""
    out = np.array(x, dtype=float)
    for t in range(1, out.shape[-1]):
        out[..., t] = (1 - decay) * out[..., t] + decay * out[..., t - 1]
    return out


def response(x, beta, half):
    return beta * (1 - np.exp(-np.asarray(x) / half))


def generate(seed: int = 7, vary: bool = False) -> World:
    """With `vary` the true effects, carryover and curves differ from one history to the next, so a score does not rest on one truth."""
    rng, other_truth = np.random.default_rng(seed), np.random.default_rng(seed + 10_000)
    roi, decay, half = dict(TRUE_ROI), dict(DECAY), dict(BASE_SPEND)
    if vary:
        roi = {c: x * other_truth.uniform(0.6, 1.5) for c, x in roi.items()}
        decay = {c: other_truth.uniform(0, 0.6) for c in CHANNELS}
        half = {c: x * np.exp(other_truth.uniform(np.log(0.6), np.log(1.8))) for c, x in half.items()}
    beta = {c: roi[c] * BASE_SPEND[c] / (1 - np.exp(-BASE_SPEND[c] / half[c])) for c in CHANNELS}
    week = np.arange(WEEKS)
    size = rng.uniform(0.5, 2.0, REGIONS)
    season = 1 + 0.2 * np.sin(2 * np.pi * week / 52) + 0.15 * ((week % 52) >= 46)
    promo = (rng.random(WEEKS) < 0.15).astype(float)
    # demand nobody records: it lifts sales, and search spend follows it, which misleads a model fitted on history
    hidden = np.zeros((REGIONS, WEEKS))   # local, so comparing regions in the same week does not remove it
    for t in range(1, WEEKS):
        hidden[:, t] = 0.6 * hidden[:, t - 1] + rng.normal(0, HIDDEN, REGIONS)

    flight = {
        "search": season ** 1.2 * np.exp(0.09 / HIDDEN * hidden) * rng.lognormal(0, 0.15, WEEKS),
        "social": rng.lognormal(0, 0.45, WEEKS),
        "video": np.where(rng.random(WEEKS) < 0.6, 1.4, 0.35) * rng.lognormal(0, 0.15, WEEKS),
    }
    spend = {c: size[:, None] * BASE_SPEND[c] * flight[c] * rng.lognormal(0, 0.3, (REGIONS, WEEKS))
             for c in CHANNELS}
    other = size[:, None] * (BASE_SALES * season * (1 + 0.08 * promo) * (1 + hidden) * (1 + 0.0005 * week)
                             + rng.normal(0, NOISE, (REGIONS, WEEKS)))

    # matched pairs on sales before the test, then a coin toss within each pair decides who goes dark
    pre = slice(WEEKS - TEST_WEEKS - 26, WEEKS - TEST_WEEKS)
    world = World(frame=None, size=size, spend=spend, other_sales=other, test_regions=[], decay=decay, half=half, beta=beta)
    order = np.argsort((other + world.media_sales(spend))[:, pre].mean(axis=1))
    test = sorted(int(rng.permutation(order[i:i + 2])[0]) for i in range(0, REGIONS, 2))
    off = slice(WEEKS - TEST_WEEKS, WEEKS)
    world.test_regions = test
    world.planned_off = spend[TESTED][test, off].copy()
    spend[TESTED][test, off] = 0.0
    sales = other + world.media_sales(spend)

    frame = pd.DataFrame({
        "week": np.tile(week, REGIONS),
        "region": np.repeat([f"R{r + 1:02d}" for r in range(REGIONS)], WEEKS),
        "sales": sales.ravel().round(2),
        "promo": np.tile(promo, REGIONS).astype(int),
        **{f"spend_{c}": spend[c].ravel().round(2) for c in CHANNELS},
    })
    group = {f"R{r + 1:02d}": ("test" if r in test else "control") for r in range(REGIONS)}
    frame["test_group"] = frame["region"].map(group)
    world.frame = frame
    return world


def _weeks(f: pd.DataFrame, value_columns: list[str], remarks: list[str]) -> pd.DataFrame:
    """One row for each region and week, from dates or week numbers."""
    if "date" in f:
        monday = f["date"].min().normalize() - pd.Timedelta(days=int(f["date"].min().weekday()))
        day = f["date"].dt.normalize()
        f["week"] = (day - monday).dt.days // 7 + 1
        per_week = f.assign(day=day).groupby("week")["day"].nunique()
        if per_week.max() > 1 and f.groupby(["region", "week"]).size().max() > 1:         # daily rows
            short = per_week.index[per_week < per_week.max()]
            f = f[~f["week"].isin(short)]
            how = {c: "sum" for c in value_columns} | {"test_group": "first"} | ({"promo": "max"} if "promo" in f else {})
            mixed = f.groupby("region")["test_group"].nunique()
            if (mixed > 1).any():
                raise DataError(f"Each region belongs to one group. In both groups: {listed(mixed.index[mixed > 1])}.")
            f = f.groupby(["region", "week"], as_index=False).agg(how)
            remarks.append("Daily rows were added up to weeks." + (f" {many(len(short), 'incomplete week')} at the edges {'was' if len(short) == 1 else 'were'} left out." if len(short) else ""))
        f = f.drop(columns="date", errors="ignore")
        f["start"] = (monday + pd.to_timedelta(7 * (f["week"] - 1), unit="D")).dt.strftime("%b %d, %Y").str.replace(" 0", " ")
    else:
        f["start"] = "week " + f["week"].astype(str)
    twice = f.duplicated(["region", "week"], keep=False)
    if twice.any():
        raise DataError(f"The same region and week stand in several rows with different values ({rows(twice, f)}). Each may appear once.")
    found = np.sort(f["week"].unique())
    if np.diff(found).max(initial=1) > 1:
        raise DataError("The weeks do not follow one another without a gap. If the week numbers run over the turn of the year, send a column date instead." if found[0] <= 8 and found[-1] >= 50 and np.diff(found).max() > 8
                        else f"No rows were sent for {listed(sorted(set(range(found[0], found[-1] + 1)) - set(found.tolist())))} in the order of weeks. Send every week.")
    return f


def clean(frame: pd.DataFrame) -> Clean:
    """One row for each region and week, with every spend column as a channel."""
    short = {c: name_of(c) for c in frame.columns}
    has = lambda c: bool({c.name, *c.other} & set(short.values()))
    if not all(has(c) for c in COLUMNS if c.needed):
        tidy(frame, COLUMNS)                                          # says which columns are missing
    if not has(COLUMNS[0]) and not has(COLUMNS[1]):
        raise DataError("Missing columns: week. It holds the number of the week. A column date works too.")
    channel = {c: (n[6:] if n.startswith("spend_") else n[:-6]).replace("_", " ") for c, n in short.items() if n.startswith("spend_") or n.endswith("_spend")}
    if len(channel) < 2:
        raise DataError("At least two channels with spend are needed. A column with the weekly spend of a channel starts with spend_, such as spend_search." + (f" Found: {listed(list(channel.values()))}." if channel else ""))
    if len(set(channel.values())) < len(channel):
        raise DataError("Two columns hold the spend of the same channel. Keep one of them.")
    wanted = [Column("spend_" + c.replace(" ", "_"), "number", other=(short[given],)) for given, c in channel.items()]
    done = tidy(frame, (*COLUMNS, *wanted), ("region", "week") if has(COLUMNS[0]) else ("region", "date"), AT_LEAST)
    f, remarks = done.frame, done.remarks
    spend = [c.name for c in wanted]
    f = _weeks(f, ["sales", *spend], remarks)
    mixed = f.groupby("region")["test_group"].nunique()
    if (mixed > 1).any():
        raise DataError(f"Each region belongs to one group. In both groups: {listed(mixed.index[mixed > 1])}.")
    weeks = f["week"].nunique()
    if weeks < LEAST_WEEKS:
        raise DataError(f"At least {LEAST_WEEKS} weeks are needed, because the method learns what is usual before the test. The file has {weeks}.")
    rows_of = f.groupby("region")["week"].nunique()
    gaps = rows_of.index[rows_of < weeks]
    if len(gaps) > 0.2 * len(rows_of):
        raise DataError(f"{len(gaps)} of {len(rows_of)} regions have no row for some of the {weeks} weeks, for example {listed(gaps, 3)}. Send a row for each region and week.")
    if len(gaps):
        f = f[~f["region"].isin(gaps)]
        remarks.append(f"Left out, because rows are missing for some weeks: {listed(gaps)}.")
    nothing = [c for c in spend if f[c].sum() <= 0]
    if nothing:
        f = f.drop(columns=nothing)
        remarks.append(f"Left out, because there is no spend: {listed([c[6:].replace('_', ' ') for c in nothing])}.")
    left = [c for c in spend if c not in nothing]
    if not 2 <= len(left) <= MOST_CHANNELS:
        raise DataError("At least two channels need some spend." if len(left) < 2 else f"The file has {len(left)} channels, and at most {MOST_CHANNELS} can be told apart. Add the small ones together.")
    sizes = f.drop_duplicates("region")["test_group"].value_counts()
    if min(sizes.get("test", 0), sizes.get("control", 0)) < LEAST_REGIONS:
        raise DataError(f"At least {LEAST_REGIONS} test regions and {LEAST_REGIONS} control regions are needed. The file has {sizes.get('test', 0)} and {sizes.get('control', 0)}.")
    return Clean(f.sort_values(["region", "week"], ignore_index=True), remarks)


def closed(sales: np.ndarray) -> np.ndarray:
    """(regions, weeks): weeks in which a region sold less than a fifth of its usual week, or more than five times as much."""
    top = np.quantile(sales, 0.9, axis=1)
    usual = np.array([np.median(row[row > 0.2 * t]) if row.max() > 0 else np.inf for row, t in zip(sales, top)])[:, None]
    return (sales < 0.2 * usual) | (sales > 5 * usual)


def panel(frame: pd.DataFrame) -> dict:
    """The cleaned table as (regions, weeks) arrays."""
    shape = (frame["region"].nunique(), frame["week"].nunique())
    grid = lambda c: frame[c].to_numpy(dtype=float).reshape(shape)
    channels = {c[6:].replace("_", " "): grid(c) for c in frame.columns if c.startswith("spend_")}
    promo = grid("promo") if "promo" in frame and not frame["promo"].isna().any() else None
    return {"sales": grid("sales"), "spend": channels, "promo": promo, "regions": list(frame["region"].unique()), "weeks": list(frame["start"][:shape[1]]),
            "test": frame["test_group"].to_numpy().reshape(shape)[:, 0] == "test"}
