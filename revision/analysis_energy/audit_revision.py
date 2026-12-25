"""Reconstruct the energy and weighting estimates independently from the observations."""

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
source = ROOT / "data/source_hourly_research_table.csv.gz"
raw = pd.read_csv(source, parse_dates=["time_local"]).set_index("time_local")
case = pd.read_csv(OUT / "case_hourly_all_years.csv", parse_dates=["time_local", "event_end"])
ew = pd.read_csv(OUT / "event_windows_all_years.csv")
s2 = pd.read_csv(OUT / "Data_S2_event_support_and_weights.csv")
checks = []


def check(name, value, detail=None):
    checks.append({"name": name, "pass": bool(value), "detail": detail})
    assert value, name


def close(a, b):
    return np.allclose(a, b, rtol=1e-9, atol=1e-8, equal_nan=True)


# Reconstruct every energy component directly, without using cached Rn or A.
energy = pd.DataFrame(index=raw.index)
for v in ["Rsd", "Rsu", "Rld", "Rlu"]:
    energy[v] = raw[v].where(raw["qc_" + v].eq(0) & np.isfinite(raw[v]))
for v in ["H", "LE"]:
    energy[v] = raw["raw_" + v].where(
        raw[v + "_QC"].isin([1, 2, 3]) & np.isfinite(raw["raw_" + v])
    )
energy["G"] = raw.G.where(np.isfinite(raw.G))
energy["Rn"] = energy.Rsd - energy.Rsu + energy.Rld - energy.Rlu
energy["R_EB"] = energy.Rn - energy.G - energy.H - energy.LE
vars = ["Rn", "G", "H", "LE", "R_EB"]
max_error = 0.0
checked_times = 0
checked_links = 0
for r in case.loc[case.n_controls.ge(3)].to_dict("records"):
    ts = pd.DatetimeIndex(r["control_dates"].split("|"))
    t = r["time_local"]
    re = energy.loc[ts, vars]
    ce = energy.loc[t, vars]
    assert len(ts) == r["n_controls"] and 3 <= len(ts) <= 5
    assert (ts.year == t.year).all() and (ts.hour == t.hour).all()
    assert (abs(ts - t) <= pd.Timedelta(days=30)).all()
    assert re[["H", "LE"]].notna().all().all()
    for ct in ts:
        pp = raw.loc[ct - pd.Timedelta(hours=72) : ct, "Precip"]
        assert len(pp) == 73 and pp.notna().all() and pp.eq(0).all()
    for v in ["H", "LE"]:
        assert close(r["anomaly_" + v], ce[v] - re[v].mean())
    good = re.dropna()
    for mask, ok in [("strict", len(good) == len(re)), ("min3", len(good) >= 3)]:
        ok = ok and ce.notna().all()
        assert bool(pd.notna(r[mask + "_delta_R_EB"])) == bool(ok)
        if ok:
            assert int(r[mask + "_links"]) == len(good)
            for v in vars:
                a = float(r[mask + "_delta_" + v])
                b = float(ce[v] - good[v].mean())
                max_error = max(max_error, abs(a - b))
                assert close(a, b)
    checked_times += 1
    checked_links += len(ts)
check(
    "case_reference_QC_matching_energy_rebuilt",
    True,
    {"case_times": checked_times, "links": checked_links, "max_absolute_difference": max_error},
)

check("Data_S2_two_windows_all48", len(s2) == 96 and s2.groupby("event_id").size().eq(2).all())
for w, bounds in [("early", (1, 24)), ("delayed", (25, 72))]:
    g = s2.loc[s2.window.eq(w)]
    valid = g.loc[g.supported]
    h = case.loc[
        case.period.eq("main")
        & case.lag.between(*bounds)
        & case.event_id.isin(valid.event_id)
        & case.n_controls.ge(3)
    ]
    check(
        w + "_weights_sum", close(g.event_weight.sum(), 1) and close(g.timestamp_weight.sum(), 1)
    )
    check(w + "_counts", len(h) == valid.n.sum() and valid.n.ge(3).all())
    wr = pd.read_csv(OUT / "weighting_comparison.csv")
    wr = wr.loc[wr.period.eq("main") & wr.year.eq("pooled") & wr.window.eq(w)].set_index("target")
    for v in ["H", "LE"]:
        check(
            w + "_" + v + "_pooled_hour_weighting",
            close(h["anomaly_" + v].mean(), wr.at[v, "time_mean"]),
        )
        check(
            w + "_" + v + "_event_weighting",
            close(h.groupby("event_id")["anomaly_" + v].mean().mean(), wr.at[v, "event_mean"]),
        )
    for mask in ["strict", "min3"]:
        eg = ew.loc[ew.period.eq("main") & ew.window.eq(w) & ew[mask + "_supported"]]
        hs = h.loc[h.event_id.isin(eg.event_id) & h[mask + "_delta_R_EB"].notna()]
        means = hs.groupby("event_id")[[mask + "_delta_" + v for v in vars]].mean()
        check(
            w + "_" + mask + "_component_identity",
            close(
                means[mask + "_delta_R_EB"],
                means[mask + "_delta_Rn"]
                - means[mask + "_delta_G"]
                - means[mask + "_delta_H"]
                - means[mask + "_delta_LE"],
            ),
        )
        summary = pd.read_csv(OUT / "energy_residual_summary.csv")
        row = summary.loc[
            summary["mask"].eq(mask) & summary.window.eq(w) & summary.quantity.eq("delta")
        ].iloc[0]
        check(
            w + "_" + mask + "_energy_denominator",
            len(means) == row.n_events and len(hs) == row.n_times,
        )
        check(
            w + "_" + mask + "_energy_mean",
            close(means[mask + "_delta_R_EB"].mean(), row.event_mean),
        )

availability = pd.read_csv(OUT / "availability_all_years.csv").set_index("year")
for y in [2021, 2022]:
    z = raw.loc[(raw.index.year == y) & raw.index.month.isin([5, 6, 7, 8, 9])]
    check(
        str(y) + "_full_warm_season_P_SWC",
        len(z) == 3672
        and z.Precip.notna().all()
        and z["VWC_0.1m"].notna().all()
        and z["qc_VWC_0.1m"].eq(0).all(),
    )
z = raw.loc[raw.index.year == 2022]
check(
    "2022_annual_missing_precip_only_Jan1_00",
    z.index[z.Precip.isna()].tolist() == [pd.Timestamp("2022-01-01 00:00:00")],
)
check("2022_annual_SWC_complete", z["VWC_0.1m"].notna().all() and z["qc_VWC_0.1m"].eq(0).all())
tables = json.loads((OUT / "supplement_tables.json").read_text(encoding="utf8"))["tables"]
check(
    "table_width_max7",
    all(
        len(t["headers"]) <= 7 and all(len(row) == len(t["headers"]) for row in t["rows"])
        for t in tables
    ),
)
sha = hashlib.sha256(source.read_bytes()).hexdigest()
check(
    "source_frozen_hash",
    sha == "45b081541189a5a8a999b6f5ccd518f201a0eba22a168b1c6fffcbb738569710",
)
result = {
    "all_pass": True,
    "scope": "Independent reconstruction of raw energy/QC, reference conditions, point estimates, denominators and source integrity; not independent validation of measurement accuracy, causality or full uncertainty. Bootstrap intervals were audited in the analysis implementation, not independently recomputed here.",
    "checks": checks,
}
(OUT / "independent_audit.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
)
print(json.dumps({"all_pass": True, "n_checks": len(checks), "max_energy_difference": max_error}))
