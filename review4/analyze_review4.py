"""Reconstruct the candidate pool and compare windows and baselines on matched samples."""

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INPUT = ROOT / "data"
RESULTS = ROOT / "results"
YEARS = (2023, 2024, 2025)
WINDOWS = [(1, 24), (25, 48), (49, 72), (25, 72), (1, 72)]
SEED, REPS = 20261109, 2000
FLUXES = ["H", "LE"]


def save(df, name):
    df.to_csv(
        HERE / (name + ".csv"),
        index=False,
        float_format="%.10g",
        date_format="%Y-%m-%d %H:%M:%S",
        lineterminator="\n",
    )


def read_inputs():
    def indexed(path):
        x = pd.read_csv(path, parse_dates=["time_local"]).set_index("time_local")
        assert x.index.is_unique and (x.index[1:] - x.index[:-1] == pd.Timedelta("1h")).all()
        return x

    raw = indexed(INPUT / "source_hourly_research_table.csv.gz")
    hourly = indexed(INPUT / "analysis_hourly.csv.gz")
    hourly = hourly.loc[hourly.index.year.isin(YEARS)].copy()
    # Verify valid fluxes independently from the raw columns and quality flags.
    # A finite negative flux is retained if its flag is 1, 2 or 3.
    for x in FLUXES:
        flag = x + "_QC"
        observed = raw["raw_" + x]
        passed = np.isfinite(observed) & raw[flag].isin([1, 2, 3])
        v = observed.where(passed).loc[hourly.index]
        np.testing.assert_allclose(hourly[flag], raw.loc[hourly.index, flag], equal_nan=True)
        np.testing.assert_allclose(hourly[x], v, equal_nan=True)
        hourly[x + "_valid"] = passed.loc[hourly.index]
    hourly["joint"] = hourly.H_valid & hourly.LE_valid
    # A reference requires 73 zero readings through and including the target hour.
    dry = raw.Precip.eq(0).rolling(73, min_periods=73).sum().eq(73)
    assert (dry.loc[hourly.index] == hourly.dry72).all()
    assert (hourly.solar_elevation.gt(0) == hourly.daylight).all()
    swc = raw["VWC_0.1m"].where(raw["qc_VWC_0.1m"].eq(0)).loc[hourly.index]
    np.testing.assert_allclose(hourly.SWC, swc, equal_nan=True)
    day = hourly.loc[hourly.daylight]
    season = day.loc[day.month.between(5, 9)]
    soil = season.SWC.dropna()
    q1, med, q3 = soil.quantile([0.25, 0.5, 0.75])
    assert (len(season), len(soil), q1, med, q3) == (6128, 6128, 0.051, 0.062, 0.091)
    save(
        pd.DataFrame(
            [
                dict(
                    years="2023-2025",
                    months="May-September",
                    daylight_hours=len(season),
                    observed_hours=len(soil),
                    depth_m=0.1,
                    unit="m3 m-3",
                    q25=q1,
                    median=med,
                    q75=q3,
                )
            ]
        ),
        "daylight_soil_water",
    )
    return hourly, day, season


def reconstruct(hourly):
    events = pd.read_csv(RESULTS / "event_catalog.csv", parse_dates=["start", "end"])
    events = events.loc[events.period.eq("main")]
    assert len(events) == 79 and events.eligible.sum() == 48
    assert events.loc[~events.eligible, "exclusion_reason"].eq("below_rain_threshold").all()
    events = events.loc[events.eligible]
    assert events.complete72.sum() == 25
    # Rebuild each event's full opportunity set, stopping before the first
    # missing or nonzero precipitation observation after the last wet hour.
    opportunities = []
    follow = []
    for e in events.itertuples():
        assert e.end.month in range(5, 10) and e.start.month in range(5, 10)
        assert hourly.at[e.end, "Precip"] > 0
        stop, reason = 73, "complete"
        lags = []
        for lag in range(1, 73):
            t = e.end + pd.Timedelta(hours=lag)
            rain = hourly.at[t, "Precip"]
            if not np.isfinite(rain) or rain > 0:
                stop = lag
                reason = "rain" if np.isfinite(rain) else "missing_precipitation"
                break
            if hourly.at[t, "daylight"]:
                lags.append(lag)
                opportunities.append((e.event_id, e.end, t, lag))
        assert stop == e.censor_h
        follow.append(
            dict(
                event_id=e.event_id,
                event_end=e.end,
                censor_h=stop,
                reason=reason,
                early_hours=sum(l <= 24 for l in lags),
                delayed_hours=sum(l > 24 for l in lags),
            )
        )
    f = pd.DataFrame(follow)
    assert len(f[f.delayed_hours == 0]) == 5
    assert f.loc[f.delayed_hours == 0, "reason"].eq("rain").all()
    save(f, "event_followup")
    k = ["event_id", "event_end", "time_local", "lag"]
    post = pd.DataFrame(opportunities, columns=k)
    assert post.time_local.is_unique
    actual = pd.read_csv(RESULTS / "event_hourly.csv", parse_dates=["time_local", "event_end"])
    actual = actual.loc[actual.period.eq("main")].reset_index(drop=True)
    pd.testing.assert_frame_equal(post[k], actual[k])
    return post, actual


def match(post, day, actual):
    qc = ["H_QC", "LE_QC", "H_valid", "LE_valid", "joint"]
    post = post.join(day[["year", "hour", "month"] + qc], on="time_local")
    post["in_season"] = post.month.between(5, 9)
    post["six_h_bin_end"] = ((post.lag - 1) // 6 + 1) * 6
    post = post.rename(columns={"time_local": "case_time"}).drop(columns="month")
    dry = day.loc[day.dry72, ["year", "hour", "month"] + qc].reset_index()
    dry["in_season"] = dry.month.between(5, 9)
    dry = dry.rename(columns={"time_local": "control_time"}).drop(columns="month")
    pairs = post.merge(dry, on=["year", "hour"], suffixes=("_case", "_dry"))
    pairs["day_offset"] = (pairs.control_time - pairs.case_time).dt.days
    pairs = pairs.loc[pairs.day_offset.abs().between(1, 30)].copy()
    pairs["distance"] = pairs.day_offset.abs()
    pairs = pairs.sort_values(["case_time", "distance", "control_time"]).drop(columns="distance")
    assert not pairs.duplicated(["case_time", "control_time"]).any()
    # A rank exists for each valid dry candidate, even if the case itself fails.
    g = pairs.groupby("case_time")
    pairs["rank_if_valid"] = g.joint_dry.cumsum().where(pairs.joint_dry)
    pairs["valid_dry_options"] = g.joint_dry.transform("sum")
    pairs["decision"] = np.select(
        [
            ~pairs.joint_case,
            ~pairs.joint_dry,
            pairs.valid_dry_options.lt(3),
            pairs.rank_if_valid.gt(5),
        ],
        ["case_failed_qc", "dry_failed_qc", "fewer_than_3_valid_dry", "outside_nearest_5"],
        default="selected",
    )
    chosen = pairs.loc[pairs.decision.eq("selected")]
    post["dry_options"] = post.case_time.map(g.size()).fillna(0).astype(int)
    post["valid_dry_options"] = post.case_time.map(g.joint_dry.sum()).fillna(0).astype(int)
    post["n_selected"] = (
        post.case_time.map(chosen.groupby("case_time").size()).fillna(0).astype(int)
    )
    post["decision"] = np.select(
        [~post.joint, post.valid_dry_options.lt(3)],
        ["case_failed_qc", "fewer_than_3_valid_dry"],
        default="matched",
    )
    np.testing.assert_array_equal(post.n_selected, actual.n_controls.fillna(0))
    links = pd.read_csv(
        RESULTS / "matched_control_links.csv", parse_dates=["case_time", "control_time"]
    )
    links = links.loc[links.case_time.dt.year.isin(YEARS) & links.qc.eq(3)]
    keys = ["case_time", "control_time"]
    pd.testing.assert_frame_equal(
        chosen[keys].sort_values(keys).reset_index(drop=True),
        links[keys].sort_values(keys).reset_index(drop=True),
    )
    assert len(chosen) == 5746 and chosen.control_time.nunique() == 1154
    assert (post.decision == "matched").sum() == 1160
    assert (post.decision == "fewer_than_3_valid_dry").sum() == 4
    # Validate signs and timing of matched anomalies and weather residuals.
    for x in FLUXES:
        dry_mean = chosen.control_time.map(day[x]).groupby(chosen.case_time).mean()
        delta = post.case_time.map(day[x]) - post.case_time.map(dry_mean)
        np.testing.assert_allclose(delta, actual["anomaly_" + x], atol=1e-5, equal_nan=True)
        residual = (actual[x] - actual["background_" + x]).where(post.joint)
        np.testing.assert_allclose(residual, actual["residual_" + x], atol=1e-5, equal_nan=True)
    save(post, "post_opportunities")
    save(pairs, "candidate_pairs")
    return post, pairs


def summarize_qc(post, pairs, season, actual):
    def window(a, b, scope="full"):
        p = post.loc[post.lag.between(a, b)]
        d = pairs.loc[pairs.lag.between(a, b)]
        if scope == "season":
            p = p.loc[p.in_season]
            d = d.loc[d.in_season_case & d.in_season_dry]
        elif scope == "valid_case_only":
            p = p.loc[p.joint]
            d = d.loc[d.joint_case]
        # Deduplicate after choosing the lag window and denominator.
        d = d.drop_duplicates("control_time")
        n = p.loc[p.decision.eq("matched")].groupby("event_id").size()
        return dict(
            period=scope,
            lag_start=a,
            lag_end=b,
            events=p.event_id.nunique(),
            post_valid=p.joint.sum(),
            post_total=len(p),
            post_pct=100 * p.joint.mean(),
            dry_valid=d.joint_dry.sum(),
            dry_total=len(d),
            dry_pct=100 * d.joint_dry.mean(),
            matched=n.sum(),
            supported_events=n.ge(3).sum(),
            supported_hours=n[n >= 3].sum(),
        )

    table = pd.DataFrame([window(a, b) for a, b in WINDOWS])
    figure = pd.DataFrame([window(a, a + 5) for a in range(1, 73, 6)])
    # The event minimum is not applied to six-hour bins. These show availability.
    figure = figure.drop(columns=["supported_events", "supported_hours"])
    extra = pd.DataFrame([window(1, 72, k) for k in ("season", "valid_case_only")])
    cal = season.loc[season.dry72]
    assert (season.joint.sum(), len(season), cal.joint.sum(), len(cal)) == (
        4111,
        6128,
        1645,
        2637,
    )
    names = ["post_valid", "post_total", "dry_valid", "dry_total"]
    assert table[names].iloc[-1].tolist() == [1164, 1552, 2191, 3653]
    assert extra[names].iloc[0].tolist() == [1154, 1540, 1615, 2571]
    assert extra[names].iloc[1].tolist() == [1164, 1164, 2170, 3522]
    assert figure.post_total.sum() == len(actual) and figure.post_valid.sum() == post.joint.sum()
    # 'matched' precedes the minimum of three matched hours per event-window.
    # For the restricted views it describes the original matches of the retained
    # cases, not a new match excluding April and October controls.
    ew = pd.read_csv(RESULTS / "event_window_effects.csv")
    ew = ew.loc[ew.period.eq("main")]
    for idx, name in enumerate(["early", "late1", "late2", "delayed"]):
        x = ew.loc[ew.window.eq(name)]
        y = x.loc[x.supported]
        assert len(y) == table.at[idx, "supported_events"]
        assert y.matched_pairs.sum() == table.at[idx, "supported_hours"]
        assert x.observed_pairs.sum() == table.at[idx, "post_valid"]
        assert x.matched_pairs.sum() == table.at[idx, "matched"]
    # Contextual denominators. The dry-candidate subset is not a disjoint stratum.
    rows = []
    for label, d in [
        ("all_daylight", season),
        ("all_dry", cal),
        ("post_rainfall", post.loc[post.in_season]),
        (
            "candidate_dry",
            pairs.loc[pairs.in_season_case & pairs.in_season_dry]
            .drop_duplicates("control_time")
            .rename(columns={"joint_dry": "joint"}),
        ),
    ]:
        rows.append(
            dict(group=label, valid=d.joint.sum(), total=len(d), pct=100 * d.joint.mean())
        )
    save(pd.DataFrame(rows), "seasonal_availability")
    save(pd.concat([table, extra], ignore_index=True), "Table_S19")
    save(figure, "Figure_S3")
    print(table.to_string(index=False))
    print(extra.to_string(index=False))
    print(figure.to_string(index=False))


def paired_resampling(values, rng):
    """Resample complete paired rows in event-end blocks within each year."""
    # Row index includes year, event end and ID. Preserve the original
    # share of events from each year regardless of the drawn block sizes.
    n = len(values)
    out = np.zeros((REPS, values.shape[1]))
    blocks = 0
    for _, group in values.groupby(level="year"):
        block = group.index.get_level_values("event_end").dayofyear // 14
        gb = group.groupby(block)
        sums, counts = gb.sum().to_numpy(), gb.size().to_numpy()
        k = len(counts)
        blocks += k
        draw = rng.integers(0, k, size=(REPS, k)) if k > 1 else np.zeros((REPS, 1), int)
        out += (len(group) / n) * sums[draw].sum(axis=1) / counts[draw].sum(axis=1)[:, None]
    return blocks, out


def paired_comparison(actual):
    keep = ["year", "event_end", "event_id"]
    cal, wea = (["anomaly_" + x for x in FLUXES], ["residual_" + x for x in FLUXES])
    available = actual.dropna(subset=cal).copy()
    early = available.loc[available.lag <= 24]
    late = available.loc[available.lag > 24]
    support = lambda x: x.groupby(keep).size().loc[lambda n: n >= 3].index
    same_event = support(early).intersection(support(late))
    assert len(same_event) == 43
    both = late.dropna(subset=wea)
    same_hour = support(both)
    assert len(same_hour) == 42
    included = available.set_index(keep).index.isin(same_event)
    identical = both.set_index(keep).index.isin(same_hour)
    core = available.loc[included, keep + ["time_local", "lag"] + cal + wea].copy()
    core["both_windows"] = True
    core["both_baselines_delayed"] = core.time_local.isin(both.loc[identical, "time_local"])
    assert core.both_baselines_delayed.sum() == identical.sum() == 648
    save(core, "paired_hours")
    rng = np.random.default_rng(SEED)
    totals, by_event = [], []
    records = [
        (
            "fixed_events",
            same_event,
            [
                ("pooled_1_72", available, cal),
                ("early_1_24", early, cal),
                ("delayed_25_72", late, cal),
            ],
            "delayed_minus_early",
        ),
        (
            "fixed_hours",
            same_hour,
            [("calendar_25_72", both, cal), ("weather_25_72", both, wea)],
            "weather_minus_calendar",
        ),
    ]
    for label, ids, rows, diff in records:
        parts, counts = {}, {}
        for name, sub, cols in rows:
            g = sub.groupby(keep)
            z = g[cols].mean().loc[ids]
            z.columns = FLUXES
            assert z.notna().all().all()
            parts[name] = z
            counts[name] = g.size().loc[ids]
        # Within-event paired differences, with signs determined by the names.
        parts[diff] = parts[rows[-1][0]] - parts[rows[-2][0]]
        values = pd.concat(parts, axis=1)
        blocks, boot = paired_resampling(values, rng)
        frame = pd.DataFrame(boot, columns=values.columns)
        np.testing.assert_allclose(
            frame[diff], frame[rows[-1][0]] - frame[rows[-2][0]], atol=1e-10
        )
        for name, z in parts.items():
            rec = dict(
                comparison=label,
                choice=name,
                events=len(z),
                hours=counts[name].sum() if name in counts else np.nan,
                blocks=blocks,
            )
            for x in FLUXES:
                rec[x] = z[x].mean()
                rec[x + "_low"], rec[x + "_high"] = np.quantile(frame[(name, x)], [0.025, 0.975])
            totals.append(rec)
            by_event.append(z.assign(comparison=label, choice=name, hours=counts.get(name)))
    estimates = pd.DataFrame(totals)
    assert estimates.hours.dropna().tolist()[-2:] == [648, 648]
    save(estimates, "Table_S21")
    save(pd.concat(by_event).reset_index(), "paired_event_means")
    print(estimates.to_string(index=False))


def main():
    hourly, day, season = read_inputs()
    post, actual = reconstruct(hourly)
    post, pairs = match(post, day, actual)
    summarize_qc(post, pairs, season, actual)
    paired_comparison(actual)


if __name__ == "__main__":
    main()
