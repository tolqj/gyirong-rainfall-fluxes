"""Independent source-to-result validation, without invoking analysis functions."""

from pathlib import Path
import json, hashlib
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / "results"
source = root / "data/source_hourly_research_table.csv.gz"
raw = pd.read_csv(source, parse_dates=["time_local"]).set_index("time_local")
cat = pd.read_csv(out / "event_catalog.csv", parse_dates=["start", "end"])
hour = pd.read_csv(out / "event_hourly.csv", parse_dates=["time_local", "event_end"])
win = pd.read_csv(out / "event_window_effects.csv")
summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
checks = {}
errors = []


def record(name, ok, detail=None):
    checks[name] = {"pass": bool(ok), "detail": detail}
    if not ok:
        errors.append(name)


hash_now = hashlib.sha256(source.read_bytes()).hexdigest()
record("original_source_hash", hash_now == summary["source_sha256"])
record("no_duplicate_event_ids", cat.event_id.is_unique)
record("no_duplicate_event_hours", not hour.duplicated(["event_id", "time_local"]).any())
eligible = cat.loc[cat.eligible]
for row in eligible.itertuples():
    p = raw.loc[row.start : row.end, "Precip"]
    prev = raw.loc[
        row.start - pd.Timedelta(hours=24) : row.start - pd.Timedelta(hours=1), "Precip"
    ]
    ok = (
        p.notna().all()
        and abs(p.sum() - row.rain_mm) < 1e-6
        and p.sum() >= 1 - 1e-8
        and len(prev) == 24
        and prev.notna().all()
        and prev.eq(0).all()
    )
    if not ok:
        errors.append("event_rule_" + row.event_id)
record(
    "all_eligible_event_precipitation_rules",
    not any(x.startswith("event_rule_") for x in errors),
    len(eligible),
)

pair_error = 0
controls_error = 0
anomaly_error = 0
case_sums = []
for row in hour.itertuples():
    src = raw.loc[row.time_local]
    # Verify the strict-QC values directly from raw_H/raw_LE, not copied H/LE.
    for v in ["H", "LE"]:
        expected = src["raw_" + v] if src[v + "_QC"] in [1, 2, 3] else np.nan
        actual = getattr(row, v)
        if not (pd.isna(expected) and pd.isna(actual)) and not np.isclose(
            expected, actual, atol=1e-4, rtol=1e-8
        ):
            pair_error += 1
    event = eligible.loc[eligible.event_id.eq(row.event_id)].iloc[0]
    post = raw.loc[event.end + pd.Timedelta(hours=1) : row.time_local, "Precip"]
    if not (post.notna().all() and post.eq(0).all()):
        pair_error += 1
    if pd.isna(row.anomaly_LE):
        continue
    controls = [pd.Timestamp(x) for x in row.control_dates.split("|")]
    for t in controls:
        p = raw.loc[t - pd.Timedelta(hours=72) : t, "Precip"]
        z = raw.loc[t]
        if not (
            t.year == row.time_local.year
            and t.hour == row.time_local.hour
            and abs((t - row.time_local).total_seconds()) <= 30 * 86400
            and t != row.time_local
            and len(p) == 73
            and p.notna().all()
            and p.eq(0).all()
            and z.H_QC in [1, 2, 3]
            and z.LE_QC in [1, 2, 3]
        ):
            controls_error += 1
    expH = raw.loc[controls, "raw_H"].mean()
    expLE = raw.loc[controls, "raw_LE"].mean()
    if abs(row.H - expH - row.anomaly_H) > 1e-4 or abs(row.LE - expLE - row.anomaly_LE) > 1e-4:
        anomaly_error += 1
record(
    "source_target_and_postrain_checks",
    pair_error == 0,
    {"errors": pair_error, "hours": len(hour)},
)
record(
    "reference_history_year_hour_and_QC_checks", controls_error == 0, {"errors": controls_error}
)
record("independent_hourly_anomaly_reconstruction", anomaly_error == 0, {"errors": anomaly_error})

for window, lo, hi in [("early", 1, 24), ("delayed", 25, 72)]:
    part = hour.loc[
        hour.year.le(2025)
        & hour.lag.between(lo, hi)
        & hour.anomaly_LE.notna()
        & hour.anomaly_H.notna()
    ]
    groups = part.groupby("event_id")
    eventmeans = groups[["anomaly_H", "anomaly_LE"]].mean().loc[groups.size() >= 3]
    saved = win.loc[win.year.le(2025) & win.window.eq(window) & win.supported].set_index(
        "event_id"
    )
    record(
        window + "_event_membership", set(eventmeans.index) == set(saved.index), len(eventmeans)
    )
    for var in ["anomaly_H", "anomaly_LE"]:
        reported = next(
            x for x in summary["main_effects"] if x["window"] == window and x["variable"] == var
        )
        independently = float(eventmeans[var].mean())
        record(
            window + "_" + var + "_equal_event_mean",
            abs(independently - reported["mean"]) < 1e-5,
            {"independent": independently, "reported": reported["mean"]},
        )

pred = pd.read_csv(out / "model_predictions.csv")
for year in [2023, 2024, 2025, 2026]:
    masks = {name: set(g.time_local) for name, g in pred.loc[pred.year.eq(year)].groupby("model")}
    record(
        f"model_common_mask_{year}",
        len(set(map(frozenset, masks.values()))) == 1,
        {k: len(v) for k, v in masks.items()},
    )

score = pd.read_csv(out / "model_scores.csv")
for name in ["Weather", "State", "Memory"]:
    z = pred.loc[pred.year.le(2025) & pred.model.eq(name)]
    for target in ["H", "LE"]:
        val = np.abs(z["pred_" + target] - z[target]).mean()
        stored = score.loc[
            score.year.eq("pooled")
            & score.model.eq(name)
            & score.target.eq(target)
            & score.population.eq("all_daylight"),
            "MAE",
        ].iloc[0]
        record(
            f"{name}_{target}_MAE_recalculation",
            abs(val - stored) < 1e-5,
            {"independent": val, "reported": stored},
        )

result = {
    "source_sha256": hash_now,
    "all_pass": not errors,
    "checks": checks,
    "failures": errors,
    "scope": "independent reconstruction of source QC, dry event/control conditions, matched anomalies, event-weighted means and model scores; does not certify causal identification",
}
(out / "independent_validation.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=False, indent=2))
if errors:
    raise SystemExit(1)
