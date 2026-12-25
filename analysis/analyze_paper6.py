"""Match Gyirong rainfall events to dry reference hours and estimate flux differences.

No target labels are imputed. Original source tables are read-only.
The analysis is conditional and observational, not a causal estimate or forecast.
"""

from __future__ import annotations
import hashlib, json, sys, platform
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "source_hourly_research_table.csv.gz"
OUT = ROOT / "results"
DAT = ROOT / "data"
PROTO = ROOT / "protocol"
for directory in [OUT, DAT, PROTO]:
    directory.mkdir(parents=True, exist_ok=True)
SEED = 20261109
RNG = np.random.default_rng(SEED)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for x in iter(lambda: f.read(1024 * 1024), b""):
            h.update(x)
    return h.hexdigest()


def dump(obj, path):
    def default(x):
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        if isinstance(x, (pd.Timestamp, datetime)):
            return x.isoformat()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x).__name__)

    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=default, allow_nan=False),
        encoding="utf-8",
    )


def save_csv(d, name):
    d.to_csv(OUT / name, index=False, encoding="utf-8-sig", float_format="%.9g")


def finite_or_none(x):
    return float(x) if pd.notna(x) and np.isfinite(x) else None


protocol_path = PROTO / "protocol_frozen.json"
protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
assert protocol["source_sha256"] == sha(SOURCE), "Hourly input differs from the protocol"
assert protocol["seed"] == SEED

df = pd.read_csv(SOURCE, parse_dates=["time_local"])
assert df["time_local"].is_unique
assert (df.time_local.diff().iloc[1:] == pd.Timedelta(hours=1)).all()
df = df.set_index("time_local").sort_index()
df["year"] = df.index.year
df["month"] = df.index.month
df["hour"] = df.index.hour
df["doy"] = df.index.dayofyear
for c in [
    "Ta_2m",
    "RH_2m",
    "WS_10m",
    "Rsd",
    "Rsu",
    "Rld",
    "Rlu",
    "soilT_0.1m",
    "soilT_0.2m",
    "VWC_0.1m",
]:
    qc = "qc_" + c
    assert qc in df
    df.loc[~df[qc].eq(0), c] = np.nan
df.loc[df.Precip < 0, "Precip"] = np.nan
for target in ["H", "LE"]:
    check = df["raw_" + target].where(df[target + "_QC"].isin([1, 2, 3]))
    assert np.allclose(df[target], check, equal_nan=True)
    check6 = df["raw_" + target].where(df[target + "_QC"].isin([1, 2, 3, 4, 5, 6]))
    assert np.allclose(df[target + "_q6"], check6, equal_nan=True)
df["Rn"] = df.Rsd - df.Rsu + df.Rld - df.Rlu
df["VPD"] = 0.6108 * np.exp(17.27 * df.Ta_2m / (df.Ta_2m + 237.3)) * (1 - df.RH_2m / 100)
df.loc[(df.RH_2m < 0) | (df.RH_2m > 100), "VPD"] = np.nan
gamma = 2 * np.pi / 365 * (df.doy - 1 + (df.hour - 12) / 24)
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
ha = np.deg2rad((df.hour * 60 + eqtime + 4 * 85.29 - 60 * 8) / 4 - 180)
cosz = np.sin(np.deg2rad(28.86)) * np.sin(decl) + np.cos(np.deg2rad(28.86)) * np.cos(
    decl
) * np.cos(ha)
df["solar_elevation"] = np.rad2deg(np.arcsin(np.clip(cosz, -1, 1)))
df["daylight"] = df.solar_elevation > 0
df["doy_sin"] = np.sin(2 * np.pi * df.doy / 365.25)
df["doy_cos"] = np.cos(2 * np.pi * df.doy / 365.25)
df["swc_past24"] = df["VWC_0.1m"].shift(1).rolling(24, min_periods=18).mean()
df["swc_past72"] = df["VWC_0.1m"].shift(1).rolling(72, min_periods=54).mean()
df["rain_past72"] = df.Precip.shift(1).rolling(72, min_periods=72).sum()
df["dry72"] = df.Precip.eq(0) & df.Precip.shift(1).rolling(72, min_periods=72).max().eq(0)
df["SWC"] = df["VWC_0.1m"]
main_mask = df.year.isin([2023, 2024, 2025]) & df.month.between(5, 9)
supp_mask = df.year.eq(2026) & df.month.between(5, 9)
warm_mask = main_mask | supp_mask

# Availability tables preserve all scheduled hours as denominator.
availability = []
for (y, m), g in df.loc[df.year.between(2023, 2026)].groupby(["year", "month"]):
    for day in ["all", "day", "night"]:
        z = g if day == "all" else g.loc[g.daylight if day == "day" else ~g.daylight]
        availability.append(
            {
                "year": y,
                "month": m,
                "daypart": day,
                "scheduled": len(z),
                "H_n": z.H.notna().sum(),
                "LE_n": z.LE.notna().sum(),
                "joint_n": z[["H", "LE"]].notna().all(axis=1).sum(),
                "precip_n": z.Precip.notna().sum(),
                "swc_n": z.SWC.notna().sum(),
            }
        )
av = pd.DataFrame(availability)
av["joint_percent"] = 100 * av.joint_n / av.scheduled
save_csv(av, "availability_monthly.csv")
ah = []
for (y, h), g in df.loc[warm_mask].groupby(["year", "hour"]):
    ah.append(
        {
            "year": y,
            "hour": h,
            "scheduled": len(g),
            "joint_n": g[["H", "LE"]].notna().all(axis=1).sum(),
            "mean_H": g.H.mean(),
            "mean_LE": g.LE.mean(),
            "mean_Rn": g.Rn.mean(),
            "mean_swc": g.SWC.mean(),
            "wet_hours": g.Precip.gt(0).sum(),
        }
    )
save_csv(pd.DataFrame(ah), "availability_hourly.csv")


def find_events(gap_h=24, min_rain=1.0):
    rows = []
    for year in [2023, 2024, 2025, 2026]:
        yr = df.loc[df.year.eq(year)]
        p = yr.Precip.to_numpy()
        ts = yr.index
        wet = np.flatnonzero(np.isfinite(p) & (p > 0))
        groups = []
        current = []
        for i in wet:
            if current:
                inter = p[current[-1] + 1 : i]
                split = (
                    len(inter) >= gap_h and np.all(np.isfinite(inter)) and np.all(inter == 0)
                ) or np.any(~np.isfinite(inter))
                if split:
                    groups.append(current)
                    current = []
            current.append(i)
        if current:
            groups.append(current)
        for group in groups:
            first, last = group[0], group[-1]
            if not (5 <= ts[first].month <= 9 and 5 <= ts[last].month <= 9):
                continue
            antecedent = p[max(0, first - gap_h) : first]
            pre_complete = (
                len(antecedent) == gap_h
                and np.all(np.isfinite(antecedent))
                and np.all(antecedent == 0)
            )
            precip_complete = np.isfinite(p[first : last + 1]).all()
            rain = float(np.nansum(p[first : last + 1]))
            after = p[last + 1 : last + 73]
            bad = np.flatnonzero((~np.isfinite(after)) | (after > 0))
            censor_h = int(bad[0] + 1) if len(bad) else len(after) + 1
            nextwet = np.flatnonzero(np.isfinite(p[last + 1 :]) & (p[last + 1 :] > 0))
            next_rain_h = int(nextwet[0] + 1) if len(nextwet) else np.nan
            complete72 = len(after) == 72 and np.isfinite(after).all() and np.all(after == 0)
            pre = yr.iloc[max(0, first - 24) : first]
            pre_n = pre.SWC.notna().sum()
            swc = float(pre.SWC.mean()) if pre_n >= 12 else np.nan
            flags = []
            if not pre_complete:
                flags.append("unverified_antecedent_dry_gap")
            if not precip_complete:
                flags.append("precip_missing_inside_event")
            if rain < min_rain - 1e-8:
                flags.append("below_rain_threshold")
            if pre_n < 12:
                flags.append("antecedent_swc_support")
            row = {
                "event_id": f"{year}_{ts[first].strftime('%m%d%H')}",
                "year": year,
                "start": ts[first],
                "end": ts[last],
                "rain_mm": rain,
                "duration_h": last - first + 1,
                "rain_hours": len(group),
                "antecedent_swc": swc,
                "antecedent_swc_n": pre_n,
                "antecedent_Ta": pre.Ta_2m.mean(),
                "antecedent_VPD": pre.VPD.mean(),
                "antecedent_Rn": pre.Rn.mean(),
                "next_rain_h": next_rain_h,
                "censor_h": censor_h,
                "complete72": complete72,
                "precip_complete": precip_complete,
                "pre_dry_verified": pre_complete,
                "eligible": not flags,
                "exclusion_reason": ";".join(flags),
                "gap_h": gap_h,
                "rain_threshold": min_rain,
                "period": "main" if year <= 2025 else "supplement",
            }
            rows.append(row)
    return pd.DataFrame(rows)


events = find_events()
moisture_cut = events.loc[events.eligible & events.year.le(2025), "antecedent_swc"].median()
events["moisture_group"] = np.where(
    events.antecedent_swc <= moisture_cut, "Drier antecedent", "Wetter antecedent"
)
print(
    "EVENT_AUDIT",
    events.groupby(["year", "eligible"]).size().to_dict(),
    "moisture_cut",
    moisture_cut,
    flush=True,
)

# Physical-table export is shared by all later audits and plots.
keep = [
    "year",
    "month",
    "hour",
    "daylight",
    "solar_elevation",
    "Precip",
    "H",
    "LE",
    "H_q6",
    "LE_q6",
    "H_QC",
    "LE_QC",
    "SWC",
    "soilT_0.1m",
    "Rn",
    "Rsd",
    "VPD",
    "Ta_2m",
    "WS_10m",
    "dry72",
    "swc_past24",
    "swc_past72",
    "rain_past72",
]
df.loc[df.year.between(2023, 2026), keep].reset_index().to_csv(
    DAT / "analysis_hourly.csv.gz", index=False, compression="gzip", float_format="%.9g"
)


class AdditiveSplineRidge:
    """Fixed cubic truncated-power additive basis with ridge regularization."""

    def __init__(self, features, alpha=10):
        self.features = features
        self.alpha = alpha

    def _raw(self, X):
        z = (X - self.xmean) / self.xstd
        parts = []
        for j in range(z.shape[1]):
            x = z[:, j]
            if self.features[j] in ["doy_sin", "doy_cos"]:
                parts.append(x[:, None])
                continue
            b = np.column_stack(
                [x, x * x, x * x * x] + [np.maximum(x - k, 0) ** 3 for k in self.knots[j]]
            )
            parts.append(b)
        return np.column_stack(parts)

    def fit(self, X, Y):
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        self.xmean = X.mean(axis=0)
        self.xstd = X.std(axis=0)
        self.xstd[self.xstd < 1e-10] = 1
        z = (X - self.xmean) / self.xstd
        self.knots = np.quantile(z, [0.25, 0.5, 0.75], axis=0).T
        b = self._raw(X)
        self.bmean = b.mean(axis=0)
        self.bstd = b.std(axis=0)
        self.bstd[self.bstd < 1e-10] = 1
        b = (b - self.bmean) / self.bstd
        self.ymean = Y.mean(axis=0)
        self.coef = np.linalg.solve(
            b.T @ b + self.alpha * np.eye(b.shape[1]), b.T @ (Y - self.ymean)
        )
        self.training_min = X.min(axis=0)
        self.training_max = X.max(axis=0)
        return self

    def predict(self, X):
        return (
            (self._raw(np.asarray(X, float)) - self.bmean) / self.bstd
        ) @ self.coef + self.ymean

    def export(self):
        return {k: v for k, v in self.__dict__.items()}


weather = ["Rn", "VPD", "Ta_2m", "WS_10m", "solar_elevation", "doy_sin", "doy_cos"]
state = weather + ["VWC_0.1m", "soilT_0.1m"]
memory = state + ["swc_past24", "swc_past72", "rain_past72"]
model_features = {"Weather": weather, "State": state, "Memory": memory}
joint = df[["H", "LE"]].notna().all(axis=1)
common = warm_mask & df.daylight & joint & df[memory].notna().all(axis=1)
dry_common = warm_mask & df.daylight & joint & df[weather].notna().all(axis=1) & df.dry72
predictions = []
models = {}
for year in [2023, 2024, 2025, 2026]:
    train = common & df.year.isin([2023, 2024, 2025]) & df.year.ne(year)
    test = common & df.year.eq(year)
    for name, features in model_features.items():
        model = AdditiveSplineRidge(features).fit(
            df.loc[train, features], df.loc[train, ["H", "LE"]]
        )
        pred = model.predict(df.loc[test, features])
        models[f"{name}_{year}"] = model.export()
        for i, t in enumerate(df.index[test]):
            predictions.append(
                {
                    "time_local": t,
                    "year": year,
                    "model": name,
                    "H": df.at[t, "H"],
                    "LE": df.at[t, "LE"],
                    "pred_H": pred[i, 0],
                    "pred_LE": pred[i, 1],
                    "period": "main" if year <= 2025 else "supplement",
                }
            )
    dt = dry_common & df.year.isin([2023, 2024, 2025]) & df.year.ne(year)
    target = (df.year.eq(year)) & df[weather].notna().all(axis=1) & df.daylight
    if dt.sum() >= 100:
        bg = AdditiveSplineRidge(weather).fit(df.loc[dt, weather], df.loc[dt, ["H", "LE"]])
        bh = bg.predict(df.loc[target, weather])
        models[f"Dry_reference_{year}"] = bg.export()
        df.loc[target, "background_H"] = bh[:, 0]
        df.loc[target, "background_LE"] = bh[:, 1]
        ex = (
            (df.loc[target, weather].to_numpy() < bg.training_min)
            | (df.loc[target, weather].to_numpy() > bg.training_max)
        ).any(axis=1)
        df.loc[target, "background_extrapolation"] = ex.astype(float)
    print(
        "MODEL_YEAR",
        year,
        "train",
        int(train.sum()),
        "test",
        int(test.sum()),
        "dry_train",
        int(dt.sum()),
        flush=True,
    )
dump(models, OUT / "model_coefficients.json")
preds = pd.DataFrame(predictions)
save_csv(preds, "model_predictions.csv")

# Reference matches, cached per timestamp and quality scenario.
match_cache = {}
match_records = []


def match_for(t, qc):
    key = (t, qc)
    if key in match_cache:
        return match_cache[key]
    hcol = "H" if qc == 3 else "H_q6"
    lcol = "LE" if qc == 3 else "LE_q6"
    candidates = df.loc[
        (df.year == t.year)
        & (df.hour == t.hour)
        & df.dry72
        & df.daylight
        & df[[hcol, lcol]].notna().all(axis=1)
    ]
    candidates = candidates.loc[
        (candidates.index >= t - pd.Timedelta(days=30))
        & (candidates.index <= t + pd.Timedelta(days=30))
        & (candidates.index != t)
    ]
    if len(candidates) < 3:
        match_cache[key] = None
        return None
    distance = np.abs((candidates.index - t).total_seconds())
    order = np.lexsort((candidates.index.asi8, distance))[:5]
    chosen = candidates.iloc[order]
    result = {
        "matched_H": chosen[hcol].mean(),
        "matched_LE": chosen[lcol].mean(),
        "n_controls": len(chosen),
        "matched_SWC": chosen.SWC.mean(),
        "matched_Rn": chosen.Rn.mean(),
        "matched_VPD": chosen.VPD.mean(),
        "matched_Ta": chosen.Ta_2m.mean(),
        "matched_WS": chosen.WS_10m.mean(),
        "control_dates": "|".join(x.isoformat() for x in chosen.index),
        "max_control_days": float(np.abs((chosen.index - t).total_seconds()).max() / 86400),
    }
    match_cache[key] = result
    for ct in chosen.index:
        match_records.append({"case_time": t, "control_time": ct, "qc": qc})
    return result


def extract_hourly(ev, qc=3, complete72=False, day_rule="solar"):
    rows = []
    hc = "H" if qc == 3 else "H_q6"
    lc = "LE" if qc == 3 else "LE_q6"
    for e in ev.loc[ev.eligible].itertuples():
        if complete72 and not e.complete72:
            continue
        maxh = min(72, int(e.censor_h) - 1)
        for lag in range(1, maxh + 1):
            t = e.end + pd.Timedelta(hours=lag)
            if t not in df.index:
                continue
            z = df.loc[t]
            daylight = z.daylight if day_rule == "solar" else (pd.notna(z.Rsd) and z.Rsd >= 20)
            if not daylight:
                continue
            row = {
                "event_id": e.event_id,
                "year": e.year,
                "time_local": t,
                "lag": lag,
                "rain_mm": e.rain_mm,
                "antecedent_swc": e.antecedent_swc,
                "moisture_group": (
                    "Drier antecedent"
                    if e.antecedent_swc <= moisture_cut
                    else "Wetter antecedent"
                ),
                "H": z[hc],
                "LE": z[lc],
                "SWC": z.SWC,
                "Rn": z.Rn,
                "VPD": z.VPD,
                "Ta": z.Ta_2m,
                "WS": z.WS_10m,
                "solar_elevation": z.solar_elevation,
                "background_H": z.get("background_H", np.nan),
                "background_LE": z.get("background_LE", np.nan),
                "background_extrapolation": z.get("background_extrapolation", np.nan),
                "complete72": e.complete72,
                "event_end": e.end,
                "period": "main" if e.year <= 2025 else "supplement",
            }
            row["swc_change"] = z.SWC - e.antecedent_swc
            if pd.notna(z[hc]) and pd.notna(z[lc]):
                match = match_for(t, qc)
                if match:
                    row.update(match)
                    row["anomaly_H"] = z[hc] - match["matched_H"]
                    row["anomaly_LE"] = z[lc] - match["matched_LE"]
                    row["swc_anomaly"] = z.SWC - match["matched_SWC"]
                    row["Rn_anomaly"] = z.Rn - match["matched_Rn"]
                    row["VPD_anomaly"] = z.VPD - match["matched_VPD"]
                    row["Ta_anomaly"] = z.Ta_2m - match["matched_Ta"]
                    row["WS_anomaly"] = z.WS_10m - match["matched_WS"]
                row["residual_H"] = z[hc] - z.get("background_H", np.nan)
                row["residual_LE"] = z[lc] - z.get("background_LE", np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


hourly = extract_hourly(events)
save_csv(hourly, "event_hourly.csv")
print("HOURS", len(hourly), "matched", hourly.anomaly_LE.notna().sum(), flush=True)

windows = {"early": (1, 24), "delayed": (25, 72), "late1": (25, 48), "late2": (49, 72)}
variables = [
    "H",
    "LE",
    "SWC",
    "Rn",
    "VPD",
    "Ta",
    "WS",
    "swc_change",
    "swc_anomaly",
    "anomaly_H",
    "anomaly_LE",
    "Rn_anomaly",
    "VPD_anomaly",
    "Ta_anomaly",
    "WS_anomaly",
    "residual_H",
    "residual_LE",
    "background_extrapolation",
]


def window_table(hourly):
    rows = []
    for (eid, year), g in hourly.groupby(["event_id", "year"]):
        first = g.iloc[0]
        for name, (lo, hi) in windows.items():
            w = g.loc[g.lag.between(lo, hi)]
            row = {
                "event_id": eid,
                "year": year,
                "window": name,
                "event_end": first.event_end,
                "rain_mm": first.rain_mm,
                "antecedent_swc": first.antecedent_swc,
                "moisture_group": first.moisture_group,
                "complete72": first.complete72,
                "scheduled_daylight": len(w),
                "period": "main" if year <= 2025 else "supplement",
            }
            paired = w[["H", "LE"]].notna().all(axis=1)
            matched = w.anomaly_LE.notna() & w.anomaly_H.notna()
            row["observed_pairs"] = int(paired.sum())
            row["matched_pairs"] = int(matched.sum())
            row["supported"] = bool(matched.sum() >= 3)
            for col in variables:
                # Atmospheric differences and water state are on the same matched H/LE population.
                q = w.loc[matched, col] if col in w else pd.Series(dtype=float)
                row[col + "_n"] = q.notna().sum()
                row[col] = q.mean() if len(q) >= 3 and q.notna().sum() >= 3 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


ew = window_table(hourly)
save_csv(ew, "event_window_effects.csv")
for name in ["early", "delayed"]:
    s = ew.loc[
        ew.window.eq(name), ["event_id", "observed_pairs", "matched_pairs", "supported"]
    ].rename(columns={c: f"{name}_{c}" for c in ["observed_pairs", "matched_pairs", "supported"]})
    events = events.merge(s, on="event_id", how="left")
events["core_paired_windows"] = events.early_supported.fillna(
    False
) & events.delayed_supported.fillna(False)
save_csv(events, "event_catalog.csv")


def boot_estimate(g, col, reps=2000, blockdays=14):
    z = g.loc[g[col].notna()].copy()
    n = len(z)
    if n == 0:
        return {
            "n_events": 0,
            "n_years": 0,
            "n_blocks": 0,
            "mean": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
        }
    z["block"] = (pd.to_datetime(z.event_end).dt.dayofyear // blockdays).astype(int)
    ng = z.groupby("year").size()
    weights = ng / ng.sum()
    vals = []
    nblocks = 0
    for year, yy in z.groupby("year"):
        chunks = [v[col].to_numpy(float) for _, v in yy.groupby("block")]
        nblocks += len(chunks)
        if len(chunks) == 1:
            samples = np.full(reps, chunks[0].mean())
        else:
            pick = RNG.integers(0, len(chunks), size=(reps, len(chunks)))
            sums = np.array([c.sum() for c in chunks])
            sizes = np.array([len(c) for c in chunks])
            samples = sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)
        vals.append(samples * weights.loc[year])
    boot = np.sum(vals, axis=0)
    low, high = np.quantile(boot, [0.025, 0.975]) if nblocks >= 3 and n >= 5 else (np.nan, np.nan)
    return {
        "n_events": n,
        "n_years": len(ng),
        "n_blocks": nblocks,
        "mean": z[col].mean(),
        "ci_low": low,
        "ci_high": high,
    }


stats = []
for period, pg in ew.groupby("period"):
    for w, g in pg.groupby("window"):
        for col in variables:
            res = boot_estimate(g, col)
            stats.append({"period": period, "window": w, "variable": col, **res})
effect_stats = pd.DataFrame(stats)
save_csv(effect_stats, "effect_summary.csv")
print(
    "MAIN_EFFECTS",
    effect_stats.loc[
        (effect_stats.period == "main")
        & effect_stats.window.isin(["early", "delayed"])
        & effect_stats.variable.isin(["anomaly_H", "anomaly_LE", "residual_LE", "swc_change"])
    ].to_json(orient="records"),
    flush=True,
)

curve = []
hourly["lag_bin"] = ((hourly.lag - 1) // 6) * 6 + 3.5
for (period, b), g in hourly.groupby(["period", "lag_bin"]):
    per_event = []
    for eid, z in g.groupby("event_id"):
        valid = z.anomaly_LE.notna() & z.anomaly_H.notna()
        if not valid.any():
            continue
        row = {"event_id": eid, "year": z.year.iloc[0], "event_end": z.event_end.iloc[0]}
        for col in variables:
            row[col] = z.loc[valid, col].mean() if col in z else np.nan
        per_event.append(row)
    zz = pd.DataFrame(per_event)
    if zz.empty:
        continue
    for col in variables:
        curve.append(
            {"period": period, "lag_bin": b, "variable": col, **boot_estimate(zz, col, 1000)}
        )
save_csv(pd.DataFrame(curve), "response_curve.csv")

groupstats = []
yearstats = []
for (period, w, group), g in ew.groupby(["period", "window", "moisture_group"]):
    for col in [
        "anomaly_H",
        "anomaly_LE",
        "residual_H",
        "residual_LE",
        "swc_change",
        "swc_anomaly",
    ]:
        groupstats.append(
            {
                "period": period,
                "window": w,
                "moisture_group": group,
                "variable": col,
                **boot_estimate(g, col),
            }
        )
save_csv(pd.DataFrame(groupstats), "moisture_effects.csv")
for (year, w), g in ew.groupby(["year", "window"]):
    for col in ["anomaly_H", "anomaly_LE", "residual_H", "residual_LE", "swc_change"]:
        yearstats.append({"year": year, "window": w, "variable": col, **boot_estimate(g, col)})
save_csv(pd.DataFrame(yearstats), "year_effects.csv")

# Continuous antecedent-water association with delayed effects: event-level,
# fixed simple partial linear regression. No causal mediation claim.
association = []
for window in ["early", "delayed"]:
    for target in ["anomaly_H", "anomaly_LE", "residual_H", "residual_LE"]:
        g = (
            ew.loc[ew.year.le(2025) & ew.window.eq(window)]
            .dropna(subset=[target, "antecedent_swc", "rain_mm"])
            .copy()
        )
        if len(g) < 12:
            continue
        X = np.column_stack(
            [
                np.ones(len(g)),
                g.antecedent_swc,
                np.log1p(g.rain_mm),
                g.year.eq(2024),
                g.year.eq(2025),
            ]
        ).astype(float)
        beta = np.linalg.lstsq(X, g[target].to_numpy(), rcond=None)[0]
        g["block"] = (pd.to_datetime(g.event_end).dt.dayofyear // 14).astype(int)
        draws = []
        for _ in range(2000):
            idx = []
            for _, yy in g.groupby("year"):
                chunks = [v.index.to_numpy() for _, v in yy.groupby("block")]
                pick = RNG.integers(0, len(chunks), size=len(chunks))
                idx.extend(np.concatenate([chunks[k] for k in pick]))
            z = g.loc[idx]
            xx = np.column_stack(
                [
                    np.ones(len(z)),
                    z.antecedent_swc,
                    np.log1p(z.rain_mm),
                    z.year.eq(2024),
                    z.year.eq(2025),
                ]
            ).astype(float)
            if np.linalg.matrix_rank(xx) == 5:
                draws.append(np.linalg.lstsq(xx, z[target], rcond=None)[0][1] * 0.01)
        ci = np.quantile(draws, [0.025, 0.975]) if len(draws) > 100 else [np.nan, np.nan]
        association.append(
            {
                "window": window,
                "variable": target,
                "n_events": len(g),
                "coefficient_per_0.01_swc": beta[1] * 0.01,
                "ci_low": ci[0],
                "ci_high": ci[1],
                "bootstrap_valid": len(draws),
                "adjustment": "log1p rain and year indicators",
            }
        )
save_csv(pd.DataFrame(association), "antecedent_association.csv")

# Matched-control reuse and covariate differences are explicitly audited.
mr = pd.DataFrame(match_records).drop_duplicates()
save_csv(mr, "matched_control_links.csv")
control_reuse = mr.groupby("control_time").size()
balance = []
for var in ["Rn", "VPD", "Ta", "WS", "SWC"]:
    raw = var if var != "SWC" else "SWC"
    ref = "matched_" + var
    valid = hourly[[raw, ref]].dropna()
    sd = np.sqrt((valid[raw].var() + valid[ref].var()) / 2)
    balance.append(
        {
            "variable": var,
            "n_hours": len(valid),
            "event_mean": valid[raw].mean(),
            "reference_mean": valid[ref].mean(),
            "standardized_mean_difference": (valid[raw].mean() - valid[ref].mean()) / sd,
        }
    )
save_csv(pd.DataFrame(balance), "matching_balance.csv")

# Cross-year predictive comparison uses identical held-out observations.
event_times = set(hourly.loc[hourly.H.notna() & hourly.LE.notna(), "time_local"])
preds["in_postrain_window"] = preds.time_local.isin(event_times)
score_rows = []
for (year, model), g in preds.groupby(["year", "model"]):
    for population in ["all_daylight", "postrain"]:
        z = g if population == "all_daylight" else g.loc[g.in_postrain_window]
        if z.empty:
            continue
        for target in ["H", "LE"]:
            error = z["pred_" + target] - z[target]
            score_rows.append(
                {
                    "year": year,
                    "model": model,
                    "population": population,
                    "target": target,
                    "n": len(z),
                    "MAE": np.abs(error).mean(),
                    "RMSE": np.sqrt(np.mean(error**2)),
                    "bias": error.mean(),
                    "R2": 1 - np.sum(error**2) / np.sum((z[target] - z[target].mean()) ** 2),
                }
            )
for model, g in preds.loc[preds.year.le(2025)].groupby("model"):
    for population in ["all_daylight", "postrain"]:
        z = g if population == "all_daylight" else g.loc[g.in_postrain_window]
        for target in ["H", "LE"]:
            e = z["pred_" + target] - z[target]
            score_rows.append(
                {
                    "year": "pooled",
                    "model": model,
                    "population": population,
                    "target": target,
                    "n": len(z),
                    "MAE": np.abs(e).mean(),
                    "RMSE": np.sqrt(np.mean(e**2)),
                    "bias": e.mean(),
                    "R2": 1 - np.sum(e**2) / np.sum((z[target] - z[target].mean()) ** 2),
                }
            )
save_csv(pd.DataFrame(score_rows), "model_scores.csv")

scenarios = [
    ("Primary", 1, 24, 3, False, "solar"),
    ("Rain >= 0.5 mm", 0.5, 24, 3, False, "solar"),
    ("Rain >= 2 mm", 2, 24, 3, False, "solar"),
    ("Dry gap 12 h", 1, 12, 3, False, "solar"),
    ("Dry gap 48 h", 1, 48, 3, False, "solar"),
    ("QC 1-6", 1, 24, 6, False, "solar"),
    ("Complete dry 72 h", 1, 24, 3, True, "solar"),
    ("Day Rsd >= 20", 1, 24, 3, False, "rad"),
]
sens = []
for label, rain, gap, qc, complete, day in scenarios:
    ee = find_events(gap, rain)
    hh = extract_hourly(ee, qc, complete, day)
    ww = window_table(hh)
    for w in ["early", "delayed"]:
        g = ww.loc[ww.year.le(2025) & ww.window.eq(w)]
        for var in ["anomaly_H", "anomaly_LE"]:
            sens.append(
                {
                    "scenario": label,
                    "rain_threshold": rain,
                    "gap_h": gap,
                    "qc_max": qc,
                    "complete72": complete,
                    "window": w,
                    "variable": var,
                    **boot_estimate(g, var, 1000),
                }
            )
    print(
        "SENSITIVITY",
        label,
        "eligible",
        int((ee.eligible & ee.year.le(2025)).sum()),
        "hours",
        len(hh),
        flush=True,
    )
for omitted in [2023, 2024, 2025]:
    for w in ["early", "delayed"]:
        g = ew.loc[ew.year.le(2025) & ew.year.ne(omitted) & ew.window.eq(w)]
        for var in ["anomaly_H", "anomaly_LE"]:
            sens.append(
                {
                    "scenario": f"Omit {omitted}",
                    "rain_threshold": 1,
                    "gap_h": 24,
                    "qc_max": 3,
                    "complete72": False,
                    "window": w,
                    "variable": var,
                    **boot_estimate(g, var, 1000),
                }
            )
save_csv(pd.DataFrame(sens), "sensitivities.csv")

# An objectively selected event: closest to median rain among complete-72-h,
# both-window-supported main events; no selection on effect magnitude.
example_pool = events.loc[
    events.year.le(2025) & events.eligible & events.complete72 & events.core_paired_windows
].copy()
if len(example_pool):
    example_pool["selection_distance"] = np.abs(
        np.log1p(example_pool.rain_mm) - np.log1p(example_pool.rain_mm).median()
    )
    chosen = example_pool.sort_values(["selection_distance", "start"]).iloc[0]
    z = df.loc[
        chosen.start - pd.Timedelta(hours=48) : chosen.end + pd.Timedelta(hours=72), keep
    ].reset_index()
    z["event_id"] = chosen.event_id
    z["lag_from_end_h"] = (z.time_local - chosen.end).dt.total_seconds() / 3600
    save_csv(z, "example_event_timeseries.csv")
    example = {
        "event_id": chosen.event_id,
        "start": chosen.start,
        "end": chosen.end,
        "rain_mm": chosen.rain_mm,
        "selection": "nearest log rain to complete72 supported-event median; ties earlier start",
    }
else:
    example = None

main_events = events.loc[events.year.le(2025)]
summary = {
    "source": SOURCE.relative_to(ROOT).as_posix(),
    "source_sha256": sha(SOURCE),
    "protocol_sha256": sha(protocol_path),
    "code_sha256": sha(__file__),
    "run_time": datetime.now(timezone(timedelta(hours=8))).isoformat(),
    "runtime": {
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
    },
    "event_counts": events.groupby(["period", "year"])
    .apply(
        lambda g: pd.Series(
            {
                "candidate": len(g),
                "eligible": g.eligible.sum(),
                "complete72_eligible": (g.eligible & g.complete72).sum(),
                "early_supported": g.early_supported.fillna(False).sum(),
                "delayed_supported": g.delayed_supported.fillna(False).sum(),
                "both_windows": g.core_paired_windows.sum(),
            }
        ),
        include_groups=False,
    )
    .reset_index()
    .to_dict(orient="records"),
    "main_eligible_events": int(main_events.eligible.sum()),
    "main_both_windows": int(main_events.core_paired_windows.sum()),
    "antecedent_swc_split": float(moisture_cut),
    "main_effects": [],
    "model_scores": pd.DataFrame(score_rows)
    .loc[lambda z: z.year.eq("pooled")]
    .to_dict(orient="records"),
    "controls": {
        "unique_times": int(control_reuse.size),
        "maximum_reuse": int(control_reuse.max()),
        "case_reference_links": len(mr),
        "warning": "reference dates can be reused; 14-day event-block intervals do not fully propagate reference uncertainty",
    },
    "example": example,
    "checks": {
        "source_unchanged": sha(SOURCE) == protocol["source_sha256"],
        "unique_timestamps": True,
        "regular_hourly_index": True,
        "target_QC_recomputed_from_raw": True,
        "no_label_imputation": True,
        "original_data_modified": False,
    },
    "scope": "single-site retrospective warm-season observational comparison; no event energy integration or causal attribution",
    "metadata_limitations": [
        "Precip has no supplied QC flag",
        "EC is hourly sampling of 30-minute means; exact interval anchoring not fully confirmed",
        "Exact EC processing version and 2025-2026 instrument changes not established",
        "Strict target QC changes the sampled population",
    ],
}
for row in effect_stats.loc[
    effect_stats.period.eq("main") & effect_stats.window.isin(["early", "delayed"])
].to_dict(orient="records"):
    summary["main_effects"].append(
        {k: (finite_or_none(v) if isinstance(v, float) else v) for k, v in row.items()}
    )
dump(summary, OUT / "summary.json")
text = [
    "Gyirong rainfall events",
    f"Main eligible events: {summary['main_eligible_events']}",
    f"Both-window supported events: {summary['main_both_windows']}",
    "Event counts",
    json.dumps(summary["event_counts"], ensure_ascii=False, indent=2),
    "Main event-equal effects (conditional 14-day block bootstrap intervals):",
]
for row in summary["main_effects"]:
    if row["variable"] in ["anomaly_H", "anomaly_LE", "residual_H", "residual_LE", "swc_change"]:
        text.append(str(row))
text.extend(
    [
        "Model scores",
        json.dumps(summary["model_scores"], ensure_ascii=False, indent=2),
        "Interpretation limits: observational, same-site retrospective; matched references calendar-only, weather-adjusted residuals separate; not causal; no integral energies.",
    ]
)
(OUT / "analysis_summary.txt").write_text("\n".join(text), encoding="utf-8")
manifest = {
    p.relative_to(ROOT).as_posix(): {"bytes": p.stat().st_size, "sha256": sha(p)}
    for p in list(OUT.glob("*")) + list(DAT.glob("*"))
    if p.is_file()
}
dump(manifest, OUT / "result_manifest.json")
print(
    "DONE",
    json.dumps(
        {
            "main_eligible": summary["main_eligible_events"],
            "both_windows": summary["main_both_windows"],
            "files": len(manifest),
        },
        ensure_ascii=False,
    ),
    flush=True,
)
