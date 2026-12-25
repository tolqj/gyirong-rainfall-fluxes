"""Calculate energy balance, observation weights and interannual contrasts."""

from pathlib import Path
import json, hashlib, sys
from datetime import datetime
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SOURCE = ROOT / "data" / "source_hourly_research_table.csv.gz"
OLD = ROOT / "results"
SEED = 20261217
B = 2000
WINDOWS = {"early": (1, 24), "delayed": (25, 72)}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (pd.Timestamp, datetime)):
        return x.isoformat()
    return x


def dump(x, name):
    (OUT / name).write_text(
        json.dumps(clean(x), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def save(d, name):
    d.to_csv(OUT / name, index=False, encoding="utf-8-sig", float_format="%.12g")


protocol = json.loads((OUT / "revision_protocol.json").read_text(encoding="utf8"))
assert protocol["source_sha256"] == sha(SOURCE)
assert protocol["seed"] == SEED and protocol["bootstrap_replicates"] == B

df = pd.read_csv(SOURCE, parse_dates=["time_local"]).set_index("time_local").sort_index()
assert (
    df.index.is_unique and (df.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
)
source_sha = sha(SOURCE)
assert (
    source_sha
    == json.loads((ROOT / "protocol" / "protocol_frozen.json").read_text(encoding="utf8"))[
        "source_sha256"
    ]
)
checks = []


def check(name, value, detail=""):
    checks.append({"name": name, "pass": bool(value), "detail": detail})
    assert value, (name, detail)


for t in ["H", "LE"]:
    rebuilt = df["raw_" + t].where(df[t + "_QC"].isin([1, 2, 3]) & np.isfinite(df["raw_" + t]))
    check("source_QC_" + t, np.allclose(rebuilt, df[t], equal_nan=True))
    df[t] = rebuilt
for v in ["Rsd", "Rsu", "Rld", "Rlu", "VWC_0.1m", "G_0.1m"]:
    df[v] = df[v].where(df["qc_" + v].eq(0) & np.isfinite(df[v]))
df["Precip"] = df.Precip.where(np.isfinite(df.Precip) & df.Precip.ge(0))
check("G_no_numeric_missing_codes", not df.G.isin([-9999, -99999, -999999, 9999, 99999]).any())
df["G"] = df.G.where(np.isfinite(df.G))
df["Rn"] = df.Rsd - df.Rsu + df.Rld - df.Rlu
df["R_EB"] = df.Rn - df.G - df.H - df.LE
df["SWC"] = df["VWC_0.1m"]
df["year"] = df.index.year
df["hour"] = df.index.hour
df["month"] = df.index.month
doy = df.index.dayofyear
hour = df.index.hour
gamma = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
eqtime = 229.18 * (
    0.000075
    + 0.001868 * np.cos(gamma)
    - 0.032077 * np.sin(gamma)
    - 0.014615 * np.cos(2 * gamma)
    - 0.040849 * np.sin(2 * gamma)
)
decl = (
    0.006918
    - 0.399912 * np.cos(gamma)
    + 0.070257 * np.sin(gamma)
    - 0.006758 * np.cos(2 * gamma)
    + 0.000907 * np.sin(2 * gamma)
    - 0.002697 * np.cos(3 * gamma)
    + 0.00148 * np.sin(3 * gamma)
)
ha = np.deg2rad((hour * 60 + eqtime + 4 * 85.29 - 60 * 8) / 4 - 180)
df["daylight"] = (
    np.rad2deg(
        np.arcsin(
            np.clip(
                np.sin(np.deg2rad(28.86)) * np.sin(decl)
                + np.cos(np.deg2rad(28.86)) * np.cos(decl) * np.cos(ha),
                -1,
                1,
            )
        )
    )
    > 0
)
df["dry72"] = df.Precip.eq(0) & df.Precip.shift(1).rolling(72, min_periods=72).max().eq(0)


def period(y):
    return "historical" if y < 2023 else ("main" if y < 2026 else "supplement")


events = []
for y in range(2021, 2027):
    z = df.loc[df.year.eq(y)]
    p = z.Precip.to_numpy()
    ts = z.index
    wet = np.flatnonzero(np.isfinite(p) & (p > 0))
    groups = []
    cur = []
    for i in wet:
        if cur:
            between = p[cur[-1] + 1 : i]
            if (
                len(between) >= 24 and np.isfinite(between).all() and np.all(between == 0)
            ) or np.any(~np.isfinite(between)):
                groups.append(cur)
                cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    for g in groups:
        first, last = g[0], g[-1]
        if not (5 <= ts[first].month <= 9 and 5 <= ts[last].month <= 9):
            continue
        pre = p[max(0, first - 24) : first]
        on = p[first : last + 1]
        after = p[last + 1 : last + 73]
        dry = len(pre) == 24 and np.isfinite(pre).all() and (pre == 0).all()
        bad = np.flatnonzero(~np.isfinite(after) | (after > 0))
        censor = int(bad[0] + 1) if len(bad) else len(after) + 1
        reason = (
            ("missing_precip" if not np.isfinite(after[bad[0]]) else "next_rain")
            if len(bad)
            else ("record_end" if len(after) < 72 else "complete72")
        )
        ns = int(z.SWC.iloc[max(0, first - 24) : first].notna().sum())
        rain = float(np.nansum(on))
        fail = []
        if not dry:
            fail.append("unverified_antecedent_dry_gap")
        if not np.isfinite(on).all():
            fail.append("precip_missing_inside_event")
        if rain < 1 - 1e-8:
            fail.append("below_rain_threshold")
        if ns < 12:
            fail.append("antecedent_swc_support")
        events.append(
            {
                "event_id": f"{y}_{ts[first].strftime('%m%d%H')}",
                "year": y,
                "period": period(y),
                "start": ts[first],
                "end": ts[last],
                "rain_mm": rain,
                "eligible": not fail,
                "exclusion_reason": ";".join(fail),
                "censor_h": censor,
                "censor_reason": reason,
                "complete72": len(after) == 72
                and np.isfinite(after).all()
                and (after == 0).all(),
                "antecedent_swc": z.SWC.iloc[max(0, first - 24) : first].mean()
                if ns >= 12
                else np.nan,
                "antecedent_swc_n": ns,
            }
        )
cat = pd.DataFrame(events)
save(cat, "event_catalog_all_years.csv")
oldcat = pd.read_csv(OLD / "event_catalog.csv")
for y in range(2023, 2027):
    check(
        "event_ids_" + str(y),
        set(cat.loc[cat.year.eq(y) & cat.eligible, "event_id"])
        == set(oldcat.loc[oldcat.year.eq(y) & oldcat.eligible, "event_id"]),
    )

pool = df.loc[df.dry72 & df.daylight & df[["H", "LE"]].notna().all(axis=1)]
pools = {(y, h): g for (y, h), g in pool.groupby(["year", "hour"])}
case_rows = []
links = []
energy_vars = ["Rn", "G", "H", "LE", "R_EB"]
for e in cat.loc[cat.eligible].itertuples():
    for lag in range(1, min(72, int(e.censor_h) - 1) + 1):
        t = e.end + pd.Timedelta(hours=lag)
        if t not in df.index or not df.at[t, "daylight"]:
            continue
        x = df.loc[t]
        row = {
            "event_id": e.event_id,
            "year": e.year,
            "period": e.period,
            "event_end": e.end,
            "time_local": t,
            "lag": lag,
            "paired_flux_valid": pd.notna(x.H) and pd.notna(x.LE),
            "H": x.H,
            "LE": x.LE,
            "Rn": x.Rn,
            "G": x.G,
            "R_EB": x.R_EB,
            "n_controls": 0,
            "case_energy_complete": pd.notna(x.R_EB),
            "n_complete_energy_controls": 0,
            "control_dates": "",
        }
        refs = pools.get((e.year, t.hour), pd.DataFrame())
        if row["paired_flux_valid"] and len(refs):
            refs = refs.loc[
                (refs.index >= t - pd.Timedelta(days=30))
                & (refs.index <= t + pd.Timedelta(days=30))
                & (refs.index != t)
            ]
            if len(refs) >= 3:
                dist = np.abs((refs.index - t).total_seconds())
                refs = refs.iloc[np.lexsort((refs.index.asi8, dist))[:5]]
                row["n_controls"] = len(refs)
                row["control_dates"] = "|".join(x.isoformat() for x in refs.index)
                for v in ["H", "LE"]:
                    row["matched_" + v] = refs[v].mean()
                    row["anomaly_" + v] = x[v] - refs[v].mean()
                good = refs.loc[refs[energy_vars].notna().all(axis=1)]
                row["n_complete_energy_controls"] = len(good)
                for ct, rr in refs.iterrows():
                    links.append(
                        {
                            "event_id": e.event_id,
                            "year": e.year,
                            "case_time": t,
                            "control_time": ct,
                            "lag": lag,
                            "energy_complete": pd.notna(rr.R_EB),
                        }
                    )
                for tag, ok in [("strict", len(good) == len(refs)), ("min3", len(good) >= 3)]:
                    if row["case_energy_complete"] and ok:
                        row[tag + "_links"] = len(good)
                        for v in energy_vars:
                            row[tag + "_case_" + v] = x[v]
                            row[tag + "_ref_" + v] = good[v].mean()
                            row[tag + "_delta_" + v] = x[v] - good[v].mean()
                        row[tag + "_all_plate_QC0"] = (
                            pd.notna(x["G_0.1m"]) and good["G_0.1m"].notna().all()
                        )
        case_rows.append(row)
hours = pd.DataFrame(case_rows)
links = pd.DataFrame(links)
save(hours, "case_hourly_all_years.csv")
save(links, "matched_links_all_years.csv")
oldh = pd.read_csv(OLD / "event_hourly.csv", parse_dates=["time_local"])
oldh = oldh.loc[oldh.period.eq("main")].set_index(["event_id", "time_local"])
newh = hours.loc[hours.period.eq("main")].set_index(["event_id", "time_local"])
check("main_case_timestamps", newh.index.equals(oldh.index))
for v in ["anomaly_H", "anomaly_LE"]:
    check("hourly_reconstruction_" + v, np.allclose(newh[v], oldh[v], equal_nan=True, atol=1e-6))
check(
    "original_reference_dates",
    newh.control_dates.fillna("").eq(oldh.control_dates.fillna("")).all(),
)


def paired_boot(g, col, ncol="n", seed=SEED):
    g = g.loc[g[col].notna() & g[ncol].gt(0)].copy()
    n = len(g)
    if not n:
        return {
            "n_events": 0,
            "n_times": 0,
            "n_blocks": 0,
            "event_mean": np.nan,
            "time_mean": np.nan,
            "difference": np.nan,
            "event_low": np.nan,
            "event_high": np.nan,
            "time_low": np.nan,
            "time_high": np.nan,
            "difference_low": np.nan,
            "difference_high": np.nan,
        }
    g["block"] = pd.to_datetime(g.event_end).dt.dayofyear // 14
    rng = np.random.default_rng(seed)
    eb = np.zeros(B)
    tb = np.zeros(B)
    nb = 0
    for year, z in g.groupby("year"):
        blocks = list(z.groupby("block"))
        nb += len(blocks)
        en = np.array([len(x) for _, x in blocks])
        es = np.array([x[col].sum() for _, x in blocks])
        tn = np.array([x[ncol].sum() for _, x in blocks])
        ts = np.array([(x[col] * x[ncol]).sum() for _, x in blocks])
        picks = rng.integers(0, len(blocks), size=(B, len(blocks)))
        eb += es[picks].sum(axis=1) / en[picks].sum(axis=1) * len(z) / n
        tb += ts[picks].sum(axis=1) / tn[picks].sum(axis=1) * z[ncol].sum() / g[ncol].sum()
    em = g[col].mean()
    tm = np.average(g[col], weights=g[ncol])
    res = {
        "n_events": n,
        "n_times": int(g[ncol].sum()),
        "n_blocks": nb,
        "event_mean": em,
        "time_mean": tm,
        "difference": tm - em,
    }
    for label, draw in [("event", eb), ("time", tb), ("difference", tb - eb)]:
        lo, hi = np.quantile(draw, [0.025, 0.975]) if n >= 5 and nb >= 3 else (np.nan, np.nan)
        res[label + "_low"] = lo
        res[label + "_high"] = hi
    return res


event_rows = []
for e in cat.loc[cat.eligible].itertuples():
    hh = hours.loc[hours.event_id.eq(e.event_id)]
    for w, (lo, hi) in WINDOWS.items():
        z = hh.loc[hh.lag.between(lo, hi)]
        matched = z.loc[z.n_controls.ge(3)]
        row = {
            "event_id": e.event_id,
            "year": e.year,
            "period": e.period,
            "window": w,
            "event_end": e.end,
            "rain_mm": e.rain_mm,
            "complete72": e.complete72,
            "censor_h": e.censor_h,
            "censor_reason": e.censor_reason,
            "scheduled_daylight": len(z),
            "observed_pairs": int(z.paired_flux_valid.sum()),
            "n": len(matched),
            "supported": len(matched) >= 3,
            "reference_links": int(matched.n_controls.sum()),
        }
        row["support_reason"] = (
            "supported"
            if row["supported"]
            else (
                "no_followup_daylight"
                if not len(z)
                else (
                    "insufficient_joint_flux"
                    if row["observed_pairs"] < 3
                    else "insufficient_matched_times"
                )
            )
        )
        for v in ["H", "LE"]:
            row["anomaly_" + v] = matched["anomaly_" + v].mean() if row["supported"] else np.nan
        for tag in ["strict", "min3"]:
            q = matched.loc[matched[tag + "_delta_R_EB"].notna()]
            row[tag + "_n"] = len(q)
            row[tag + "_supported"] = len(q) >= 3
            row[tag + "_links"] = int(q[tag + "_links"].sum())
            for part in ["case", "ref", "delta"]:
                for v in energy_vars:
                    row[tag + "_" + part + "_" + v] = (
                        q[tag + "_" + part + "_" + v].mean() if len(q) >= 3 else np.nan
                    )
        event_rows.append(row)
ew = pd.DataFrame(event_rows)
save(ew, "event_windows_all_years.csv")
oldw = pd.read_csv(OLD / "event_window_effects.csv")
oldw = oldw.loc[oldw.period.eq("main") & oldw.window.isin(WINDOWS)].set_index(
    ["event_id", "window"]
)
mw = ew.loc[ew.period.eq("main")].set_index(["event_id", "window"]).reindex(oldw.index)
check("main_window_counts", np.array_equal(mw.n, oldw.matched_pairs))
for v in ["anomaly_H", "anomaly_LE"]:
    check("main_event_window_" + v, np.allclose(mw[v], oldw[v], equal_nan=True, atol=1e-6))

# Data S2 keeps all 48 eligible main events in each window, including failures.
data_s2 = ew.loc[ew.period.eq("main")].copy()
for w, g in data_s2.groupby("window"):
    supported = g.supported
    total_n = g.loc[supported, "n"].sum()
    N = supported.sum()
    data_s2.loc[g.index, "event_weight"] = np.where(supported, 1 / N, 0)
    data_s2.loc[g.index, "timestamp_weight"] = np.where(supported, g.n / total_n, 0)
    for y, gg in g.groupby("year"):
        data_s2.loc[gg.index, "annual_event_share"] = gg.supported.sum() / N
        data_s2.loc[gg.index, "annual_timestamp_share"] = (
            gg.loc[gg.supported, "n"].sum() / total_n
        )
save(data_s2, "Data_S2_event_support_and_weights.csv")
figure = data_s2[
    [
        "event_id",
        "year",
        "window",
        "event_end",
        "n",
        "scheduled_daylight",
        "observed_pairs",
        "supported",
        "complete72",
        "censor_reason",
        "support_reason",
    ]
].copy()
figure["display_category"] = np.where(
    figure.supported,
    np.where(figure.complete72, "Supported; complete72h", "Supported; truncated"),
    figure.support_reason,
)
save(figure, "Figure_S1_data.csv")

support = []
weighted = []
historical = []
original = pd.read_csv(OLD / "effect_summary.csv")
for per in ["main", "historical", "supplement"]:
    for year in ["pooled"] + sorted(ew.loc[ew.period.eq(per), "year"].unique().tolist()):
        sub = ew.loc[ew.period.eq(per)]
        if year != "pooled":
            sub = sub.loc[sub.year.eq(year)]
        for w, g in sub.groupby("window"):
            zz = g.loc[g.supported, "n"]
            q = (
                zz.quantile([0.25, 0.5, 0.75])
                if len(zz)
                else pd.Series([np.nan] * 3, index=[0.25, 0.5, 0.75])
            )
            support.append(
                {
                    "period": per,
                    "year": year,
                    "window": w,
                    "eligible_events": len(g),
                    "n0": g.n.eq(0).sum(),
                    "n1": g.n.eq(1).sum(),
                    "n2": g.n.eq(2).sum(),
                    "n3": g.n.eq(3).sum(),
                    "supported_events": len(zz),
                    "min": zz.min(),
                    "q25": q.loc[0.25],
                    "median": q.loc[0.5],
                    "q75": q.loc[0.75],
                    "max": zz.max(),
                    "sum_times": zz.sum(),
                }
            )
            for v in ["H", "LE"]:
                r = paired_boot(g, "anomaly_" + v)
                r.update({"period": per, "year": year, "window": w, "target": v})
                weighted.append(r)
                if per != "main":
                    historical.append(r)
                if per == "main" and year == "pooled":
                    orig = original.loc[
                        original.period.eq("main")
                        & original.window.eq(w)
                        & original.variable.eq("anomaly_" + v)
                    ].iloc[0]
                    r.update(
                        {
                            "original_mean": orig["mean"],
                            "original_low": orig.ci_low,
                            "original_high": orig.ci_high,
                        }
                    )
                    check("original_pooled_" + w + v, abs(r["event_mean"] - orig["mean"]) < 1e-6)
                    ids = g.loc[g.supported, "event_id"]
                    hs = hours.loc[
                        hours.event_id.isin(ids)
                        & hours.lag.between(*WINDOWS[w])
                        & hours.n_controls.ge(3)
                    ]
                    check(
                        "direct_time_mean_" + w + v,
                        abs(hs["anomaly_" + v].mean() - r["time_mean"]) < 1e-10,
                    )
save(pd.DataFrame(support), "support_distribution.csv")
save(pd.DataFrame(weighted), "weighting_comparison.csv")
save(pd.DataFrame(historical), "historical_window_results.csv")

energy_summary = []
energy_components = []
energy_flow = []
energy_hour_desc = []
for tag in ["strict", "min3"]:
    for w, (lo, hi) in WINDOWS.items():
        orig_e = ew.loc[ew.period.eq("main") & ew.window.eq(w) & ew.supported]
        all_h = hours.loc[hours.period.eq("main") & hours.lag.between(lo, hi)]
        matched = all_h.loc[all_h.n_controls.ge(3)]
        g = ew.loc[ew.period.eq("main") & ew.window.eq(w) & ew[tag + "_supported"]]
        q = matched.loc[matched.event_id.isin(g.event_id) & matched[tag + "_delta_R_EB"].notna()]
        eligible_h = matched.loc[matched[tag + "_delta_R_EB"].notna()]
        energy_flow.append(
            {
                "mask": tag,
                "window": w,
                "original_supported_events": len(orig_e),
                "original_supported_times": int(orig_e.n.sum()),
                "all_matched_times": len(matched),
                "case_energy_missing_matched": int((~matched.case_energy_complete).sum()),
                "reference_condition_fail_among_case_complete": int(
                    (matched.case_energy_complete & matched[tag + "_delta_R_EB"].isna()).sum()
                ),
                "energy_complete_times_before_event_threshold": len(eligible_h),
                "supported_energy_events": len(g),
                "supported_energy_times": len(q),
                "supported_energy_links": int(q[tag + "_links"].sum()),
                "unique_reference_times": len(
                    set(
                        ct
                        for row in q.itertuples()
                        for ct in row.control_dates.split("|")
                        if pd.notna(df.at[pd.Timestamp(ct), "R_EB"])
                    )
                ),
                "event_counts_by_year": json.dumps(g.groupby("year").size().to_dict()),
                "aux_plate_QC0_times": int(q[tag + "_all_plate_QC0"].eq(True).sum()),
            }
        )
        for part in ["case", "ref", "delta"]:
            col = tag + "_" + part + "_R_EB"
            vals = g[col].dropna()
            stats = paired_boot(g, col, tag + "_n")
            stats.update(
                {
                    "mask": tag,
                    "window": w,
                    "quantity": part,
                    "sd_event_means": vals.std(),
                    "median_event_means": vals.median(),
                    "q25_event_means": vals.quantile(0.25),
                    "q75_event_means": vals.quantile(0.75),
                    "mean_absolute_event_mean": vals.abs().mean(),
                    "reference_links": int(q[tag + "_links"].sum()),
                }
            )
            energy_summary.append(stats)
            vv = q[col].dropna()
            energy_hour_desc.append(
                {
                    "mask": tag,
                    "window": w,
                    "quantity": part,
                    "n_case_times": len(vv),
                    "mean": vv.mean(),
                    "sd": vv.std(),
                    "median": vv.median(),
                    "q25": vv.quantile(0.25),
                    "q75": vv.quantile(0.75),
                    "mean_absolute": vv.abs().mean(),
                }
            )
        for v in energy_vars:
            r = paired_boot(g, tag + "_delta_" + v, tag + "_n")
            r.update({"mask": tag, "window": w, "variable": v})
            energy_components.append(r)
        err = q[tag + "_delta_R_EB"] - (
            q[tag + "_delta_Rn"]
            - q[tag + "_delta_G"]
            - q[tag + "_delta_H"]
            - q[tag + "_delta_LE"]
        )
        check(
            "energy_identity_" + tag + w,
            bool((err.abs() < 1e-9).all()),
            float(err.abs().max()) if len(err) else "no data",
        )
save(pd.DataFrame(energy_summary), "energy_residual_summary.csv")
save(pd.DataFrame(energy_components), "energy_components.csv")
save(pd.DataFrame(energy_flow), "energy_sample_flow.csv")
save(pd.DataFrame(energy_hour_desc), "energy_hourly_distribution.csv")

availability = []
for y in range(2021, 2027):
    z = df.loc[df.year.eq(y) & df.month.between(5, 9)]
    d = z.loc[z.daylight]
    ce = cat.loc[cat.year.eq(y)]
    we = ew.loc[ew.year.eq(y)]
    availability.append(
        {
            "year": y,
            "period": period(y),
            "scheduled_full_MaySep": 3672,
            "timestamps_in_source_grid": len(z),
            "daylight_in_source_grid": len(d),
            "precip_valid": int(z.Precip.notna().sum()),
            "precip_coverage_fullseason_percent": 100 * z.Precip.notna().sum() / 3672,
            "joint_HLE_all": int(z[["H", "LE"]].notna().all(axis=1).sum()),
            "joint_HLE_daylight": int(d[["H", "LE"]].notna().all(axis=1).sum()),
            "joint_daylight_percent_available_grid": 100
            * d[["H", "LE"]].notna().all(axis=1).mean(),
            "SWC_valid": int(z.SWC.notna().sum()),
            "candidate_events": len(ce),
            "eligible_events": int(ce.eligible.sum()),
            "early_supported": int(we.loc[we.window.eq("early"), "supported"].sum()),
            "delayed_supported": int(we.loc[we.window.eq("delayed"), "supported"].sum()),
            "last_source_grid_timestamp": z.index.max(),
        }
    )
save(pd.DataFrame(availability), "availability_all_years.csv")

annual = []
monthly = []
for y in [2021, 2022]:
    z = df.loc[df.year.eq(y)]
    annual.append(
        {
            "year": y,
            "source_grid_times": len(z),
            "precip_valid": int(z.Precip.notna().sum()),
            "SWC_QC0_valid": int(z.SWC.notna().sum()),
            "first_valid_precip": z.Precip.first_valid_index(),
            "last_valid_precip": z.Precip.last_valid_index(),
            "missing_precip_timestamps": "|".join(
                t.isoformat() for t in z.index[z.Precip.isna()]
            ),
        }
    )
    for mo, zz in z.groupby("month"):
        daylight = zz.loc[zz.daylight]
        monthly.append(
            {
                "year": y,
                "month": mo,
                "source_grid_times": len(zz),
                "precip_valid": int(zz.Precip.notna().sum()),
                "SWC_QC0_valid": int(zz.SWC.notna().sum()),
                "daylight_times": len(daylight),
                "joint_HLE_daylight": int(daylight[["H", "LE"]].notna().all(axis=1).sum()),
            }
        )
save(pd.DataFrame(annual), "historical_annual_availability.csv")
save(pd.DataFrame(monthly), "historical_monthly_availability.csv")


# Directly reusable <=7-column supplementary table panels.
def f(x, d=2):
    return "NA" if pd.isna(x) else f"{x:.{d}f}"


def interval(r, kind="event"):
    return (
        f(r[kind + "_mean"]) + " [" + f(r[kind + "_low"]) + ", " + f(r[kind + "_high"]) + "]"
        if pd.notna(r[kind + "_low"])
        else f(r[kind + "_mean"]) + "; no interval"
    )


def dif_ci(r):
    return (
        f(r["difference"]) + " [" + f(r["difference_low"]) + ", " + f(r["difference_high"]) + "]"
    )


win = {"early": "1–24 h", "delayed": "25–72 h"}
masknames = {
    "strict": "All original references complete",
    "min3": "At least 3 complete original references",
}
tables = []
for tag in ["strict", "min3"]:
    rows = []
    for r in energy_summary:
        if r["mask"] != tag:
            continue
        rows.append(
            [
                win[r["window"]],
                {
                    "case": "Post-rainfall",
                    "ref": "Matched dry mean",
                    "delta": "Paired difference",
                }[r["quantity"]],
                f"{r['n_events']} / {r['n_times']}",
                interval(r),
                f(r["sd_event_means"]),
                f(r["median_event_means"])
                + " ["
                + f(r["q25_event_means"])
                + ", "
                + f(r["q75_event_means"])
                + "]",
                f(r["mean_absolute_event_mean"]),
            ]
        )
    tables.append(
        {
            "caption": f"Table S13{'a' if tag == 'strict' else 'b'}. Energy balance residuals; {masknames[tag].lower()}.",
            "headers": [
                "Window",
                "Quantity",
                "Events / times",
                "Mean [95% CI]",
                "SD",
                "Median [Q1, Q3]",
                "Mean absolute",
            ],
            "rows": rows,
            "note": "All flux statistics are in W m−2 and describe equally weighted event-window means, including SD, median, quartiles and mean absolute event mean. Each window requires ≥3 complete matched case timestamps. R_EB = Rsd−Rsu+Rld−Rlu−G−H−LE. G has no direct QC flag and is not corrected again by SG. Intervals are conditional year-stratified 14-day block percentiles (2000 draws). Hour-level distributions, link counts and exclusions are supplied in the accompanying CSV files.",
        }
    )
rows = []
for r in energy_flow:
    rows.append(
        [
            masknames[r["mask"]],
            win[r["window"]],
            r["supported_energy_events"],
            r["supported_energy_times"],
            r["supported_energy_links"],
            r["unique_reference_times"],
            r["event_counts_by_year"],
        ]
    )
tables.append(
    {
        "caption": "Table S13c. Energy diagnostic sample denominators.",
        "headers": [
            "Completeness rule",
            "Window",
            "Events",
            "Case times",
            "Reference links",
            "Unique references",
            "Events by year",
        ],
        "rows": rows,
        "note": "Unique reference counts cannot be added across windows. Links count each case/reference association; they are not independent observations. Complete-mask eligibility is applied before the ≥3-case-times event-window threshold.",
    }
)
rows = []
for tag in ["strict", "min3"]:
    for w in WINDOWS:
        cs = {
            r["variable"]: r for r in energy_components if r["mask"] == tag and r["window"] == w
        }
        rows.append(
            [
                masknames[tag],
                win[w],
                cs["H"]["n_events"],
                interval(cs["Rn"]),
                interval(cs["G"]),
                interval(cs["H"]),
                interval(cs["LE"]),
            ]
        )
tables.append(
    {
        "caption": "Table S13d. Component differences on the same complete sample.",
        "headers": [
            "Completeness rule",
            "Window",
            "Events",
            "ΔRn [95% CI]",
            "ΔG [95% CI]",
            "ΔH [95% CI]",
            "ΔLE [95% CI]",
        ],
        "rows": rows,
        "note": "All entries are W m−2. Exact shared masks and weights give ΔR_EB=ΔRn−ΔG−ΔH−ΔLE; this algebraic relation is not independent validation of a physical mechanism.",
    }
)
rows = []
for r in support:
    if r["period"] == "main":
        rows.append(
            [
                str(r["year"]),
                win[r["window"]],
                r["eligible_events"],
                f"{r['n0']} / {r['n1']} / {r['n2']} / {r['n3']}",
                r["supported_events"],
                f"{f(r['min'], 0)} / {f(r['q25'])} / {f(r['median'])} / {f(r['q75'])} / {f(r['max'], 0)}",
                int(r["sum_times"]),
            ]
        )
tables.append(
    {
        "caption": "Table S14. Distribution of matched case timestamps per eligible main-period event.",
        "headers": [
            "Year",
            "Window",
            "Eligible events",
            "Events with n=0/1/2/3",
            "Supported events",
            "Supported n: min/Q1/median/Q3/max",
            "Total supported times",
        ],
        "rows": rows,
        "note": "All 48 eligible events enter each pooled window denominator. Counts n refer to matched post-rainfall daylight timestamps, not reference links or integrated hours. Supported event-windows require n≥3. Data S2 lists every event, screening stage, censoring reason and weighting factor; Figure S1 displays the individual counts.",
    }
)
rows = []
for r in weighted:
    if r["period"] == "main" and r["year"] == "pooled":
        orig = (
            f(r["original_mean"])
            + " ["
            + f(r["original_low"])
            + ", "
            + f(r["original_high"])
            + "]"
        )
        rows.append(
            [
                win[r["window"]],
                r["target"],
                f"{r['n_events']} / {r['n_times']}",
                orig,
                interval(r),
                interval(r, "time"),
                dif_ci(r),
            ]
        )
tables.append(
    {
        "caption": "Table S15. Equal-event and matched-timestamp-weighted flux differences on identical observations.",
        "headers": [
            "Window",
            "Flux",
            "Events / times",
            "Original equal-event [CI]",
            "Paired-bootstrap equal-event [CI]",
            "Timestamp-weighted [CI]",
            "Weighted−equal [CI]",
        ],
        "rows": rows,
        "note": "W m−2; 2000 paired within-year 14-day event-block draws. Original Table S4 intervals are retained. Annual event shares are fixed for equal-event estimates and annual matched-timestamp shares for timestamp-weighted estimates. Minor differences between original and new equal-event intervals arise from Monte Carlo draws. A difference interval including zero does not establish equivalence. Timestamp weighting does not correct selective missingness or censoring.",
    }
)
rows = []
for r in availability:
    rows.append(
        [
            r["year"],
            r["period"],
            r["timestamps_in_source_grid"],
            f"{r['precip_valid']} / 3672 ({f(r['precip_coverage_fullseason_percent'], 1)}%)",
            f"{r['joint_HLE_daylight']} / {r['daylight_in_source_grid']} ({f(r['joint_daylight_percent_available_grid'], 1)}%)",
            r["eligible_events"],
            f"{r['early_supported']} / {r['delayed_supported']}",
        ]
    )
tables.append(
    {
        "caption": "Table S18a. Historical and supplementary warm-season availability under the same quality and event rules.",
        "headers": [
            "Year",
            "Role",
            "Source-grid times",
            "Valid precipitation / full season",
            "Joint H/LE / daylight grid",
            "Eligible events",
            "Supported early / delayed",
        ],
        "rows": rows,
        "note": "May–September contains 3672 scheduled hourly labels per year. The 2026 source grid ends before September; precipitation coverage uses the full-season denominator, while daylight coverage uses the available source grid and therefore is not full-season coverage. 2021–2022 are post-review exploratory historical comparisons, not replacements for the 2023–2025 primary period or independent validation. QC0 soil water content is available at all 3672 May–September timestamps in both historical years. The separate annual audit finds 8759/8760 valid precipitation timestamps and 8760/8760 QC0 soil-water timestamps in 2022; the only missing precipitation label is 1 January 00:00. Current availability does not establish the original reason for excluding a year.",
    }
)
rows = []
for r in historical:
    if r["year"] != "pooled" or r["period"] == "historical":
        rows.append(
            [
                str(r["year"]),
                r["period"],
                win[r["window"]],
                r["target"],
                r["n_events"],
                r["n_times"],
                interval(r),
            ]
        )
tables.append(
    {
        "caption": "Table S18b. Exploratory historical and 2026 calendar-matched window differences.",
        "headers": [
            "Year",
            "Role",
            "Window",
            "Flux",
            "Events",
            "Matched times",
            "Equal-event mean [95% CI]",
        ],
        "rows": rows,
        "note": "Original event/reference rules and a minimum of 3 matched timestamps per event-window. 2000 year-stratified 14-day block draws; no interval below 5 events or 3 blocks. These comparisons are retrospective and may differ in seasonal and observational composition. Historical pooled denotes 2021–2022 only; no pooled estimate combines historical years with the primary period.",
    }
)
assert all(
    len(t["headers"]) <= 7 and all(len(row) == len(t["headers"]) for row in t["rows"])
    for t in tables
)
dump({"tables": tables}, "supplement_tables.json")
dump(
    {
        "source_sha256": source_sha,
        "protocol_sha256": sha(OUT / "revision_protocol.json"),
        "script_sha256": sha(__file__),
        "runtime": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
        "checks": checks,
        "all_checks_pass": all(x["pass"] for x in checks),
        "main_weighting": [
            r for r in weighted if r["period"] == "main" and r["year"] == "pooled"
        ],
        "main_support": [r for r in support if r["period"] == "main" and r["year"] == "pooled"],
        "energy_flow": energy_flow,
        "energy_residual": energy_summary,
        "availability": availability,
        "historical": historical,
    },
    "summary.json",
)
check("source_unchanged", sha(SOURCE) == source_sha)
dump({"all_pass": True, "checks": checks}, "validation.json")
print(
    json.dumps(
        clean(
            {
                "weighting": [
                    r for r in weighted if r["period"] == "main" and r["year"] == "pooled"
                ],
                "energy_flow": energy_flow,
                "historical": [
                    r for r in historical if r["period"] == "historical" and r["year"] == "pooled"
                ],
                "availability": availability,
            }
        ),
        ensure_ascii=False,
    ),
    flush=True,
)
