"""Independent verification: no import of compute_reuse or its estimators."""

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent
ROOT = P.parents[1]
checks = []


def check(name, ok, detail=None):
    checks.append({"name": name, "pass": bool(ok), "detail": detail})


def read(n, **k):
    return pd.read_csv(P / n, **k)


audit = json.loads((P / "audit_and_summary.json").read_text(encoding="utf-8"))
for path, expected in audit["input_hashes"].items():
    check(
        "input_unchanged:" + Path(path).name,
        hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected,
    )
L = read(
    "Data_S1_original_match_links.csv", parse_dates=["case_time", "control_time", "event_end"]
)
H = pd.read_csv(ROOT / "results" / "event_hourly.csv", parse_dates=["time_local", "event_end"])
H = H[(H.year <= 2025) & H.anomaly_H.notna() & H.anomaly_LE.notna()]
O = pd.read_csv(
    ROOT / "results" / "matched_control_links.csv", parse_dates=["case_time", "control_time"]
)
O = O[(O.qc == 3) & (O.case_time.dt.year <= 2025)]
check(
    "link_pairs_equal_original",
    set(zip(L.case_time, L.control_time)) == set(zip(O.case_time, O.control_time)),
)
check("block_rule_exact", bool((L.block_no == L.event_end.dt.dayofyear // 14).all()))
ref = read("Data_S1_reference_reuse.csv", parse_dates=["control_time"]).set_index("control_time")
z = L.groupby("control_time").agg(
    links_L=("case_time", "size"), events_E=("event_id", "nunique"), blocks_B=("block", "nunique")
)
check("all_reference_reuse_counts", bool((z == ref.loc[z.index, z.columns]).all().all()), len(z))
abc = read("ABC_mean_intervals.csv")
S = read("ABC_delayed_SWC_slopes.csv")
D = read("Data_S1_delete_each_cross_block_reference.csv", parse_dates=["control_time"])
W = pd.read_csv(ROOT / "results" / "event_window_effects.csv", parse_dates=["event_end"])
for window, lo, hi in [("Early", 1, 24), ("Delayed", 25, 72)]:
    ev = (
        W[
            (W.year <= 2025)
            & W.window.eq(window.lower())
            & W.anomaly_H.notna()
            & W.anomaly_LE.notna()
        ]
        .set_index("event_id")
        .sort_index()
    )
    ll = L[L.event_id.isin(ev.index) & L.lag.between(lo, hi)].copy()
    case = ll.groupby(["event_id", "case_time"])[["dH", "dLE"]].mean()
    eventY = case.groupby("event_id").mean().reindex(ev.index)
    nh = ll.groupby("event_id").case_time.nunique().to_dict()
    mc = ll.groupby("case_time").size().to_dict()
    N = len(ev)
    check(
        window + ":hour_event_values",
        np.allclose(eventY, ev[["anomaly_H", "anomaly_LE"]], atol=2e-6),
    )
    for j, target in enumerate(["H", "LE"]):
        y = eventY["d" + target]
        mu = y.mean()
        yearmean = y.groupby(ev.year).mean()
        bvar = 0.0
        for year, g in ev.groupby("year"):
            groups = {}
            for eid, row in g.iterrows():
                b = int(row.event_end.dayofyear // 14)
                groups[b] = groups.get(b, 0) + (y[eid] - yearmean[year]) / N
            G = len(groups)
            bvar += G / (G - 1) * sum(v * v for v in groups.values())
        rc = {}
        ix = {}
        for row in ll.itertuples():
            score = (getattr(row, "d" + target) - yearmean[row.year]) / (
                N * nh[row.event_id] * mc[row.case_time]
            )
            kr = (row.year, row.control_time)
            ki = (row.year, row.block, row.control_time)
            rc[kr] = rc.get(kr, 0) + score
            ix[ki] = ix.get(ki, 0) + score

        def scalar_meat(dic):
            out = 0
            for year in [2023, 2024, 2025]:
                v = [value for key, value in dic.items() if key[0] == year]
                G = len(v)
                out += G / (G - 1) * sum(x * x for x in v)
            return out

        cvar = bvar + scalar_meat(rc) - scalar_meat(ix)
        result = abc[(abc.window == window) & abc.target.eq(target)].set_index("method")
        check(
            window + ":" + target + ":B_event_level_variance",
            abs(bvar - result.at["B", "variance"]) < 1e-9,
            float(bvar),
        )
        check(
            window + ":" + target + ":C_scalar_group_variance",
            abs(cvar - result.at["C", "variance"]) < 1e-9,
            float(cvar),
        )
        check(
            window + ":" + target + ":ABC_same_point", np.allclose(result["mean"], mu, atol=1e-9)
        )
    if window == "Delayed":
        X = np.column_stack(
            [
                np.ones(N),
                ev.antecedent_swc,
                np.log1p(ev.rain_mm),
                ev.year.eq(2024),
                ev.year.eq(2025),
            ]
        ).astype(float)
        bread = np.linalg.inv(X.T @ X)
        for target in ["H", "LE"]:
            beta = np.linalg.lstsq(X, eventY["d" + target], rcond=None)[0]
            scores = X * (eventY["d" + target].to_numpy() - X @ beta)[:, None]
            M = np.zeros((5, 5))
            for year in [2023, 2024, 2025]:
                mask = ev.year.to_numpy() == year
                bb = (ev.event_end.dt.dayofyear // 14).to_numpy()[mask]
                ss = scores[mask]
                gs = [ss[bb == b].sum(axis=0) for b in sorted(set(bb))]
                G = len(gs)
                M += G / (G - 1) * sum(np.outer(g, g) for g in gs)
            vb = (bread @ M @ bread)[1, 1] * 0.0001
            r = S[(S.target == target) & S.method.eq("B")].iloc[0]
            check(
                "Slope_" + target + ":event_OLS_point",
                abs(beta[1] * 0.01 - r.estimate_per_0_01_swc) < 1e-8
                if hasattr(r, "estimate_per_0_01_swc")
                else abs(beta[1] * 0.01 - r["estimate_per_0.01_swc"]) < 1e-8,
            )
            check(
                "Slope_" + target + ":B_event_OLS_variance",
                abs(vb - r.variance) < 1e-9,
                float(vb),
            )
    # Random plus adverse/support-loss cases; direct deletion, no matrix formula.
    refs = list(D.control_time.unique())
    rng = np.random.default_rng(791)
    selected = set(rng.choice(refs, size=12, replace=False))
    dw = D[D.window == window]
    for target in ["H", "LE"]:
        sub = dw[dw.target == target]
        selected.add(sub.loc[sub.mean_change_vs_common.abs().idxmax(), "control_time"])
    selected.update(dw[dw.hours_lost > 0].control_time.head(4))
    for refstamp in sorted(pd.Timestamp(x) for x in selected):
        rem = ll[ll.control_time != refstamp]
        good = rem.groupby("case_time").size()
        rem = rem[rem.case_time.isin(good[good >= 3].index)]
        ecount = rem.groupby("event_id").case_time.nunique()
        rem = rem[rem.event_id.isin(ecount[ecount >= 3].index)]
        yy = (
            rem.groupby(["event_id", "case_time"])[["dH", "dLE"]]
            .mean()
            .groupby("event_id")
            .mean()
            .sort_index()
        )
        oc = (
            ll[ll.case_time.isin(rem.case_time.unique())]
            .groupby(["event_id", "case_time"])[["dH", "dLE"]]
            .mean()
            .groupby("event_id")
            .mean()
            .sort_index()
        )
        dr = dw[dw.control_time.eq(refstamp)].set_index("target")
        check(
            window + ":delete:" + refstamp.isoformat(),
            np.allclose(yy.mean(), dr.loc[["H", "LE"], "deleted_mean"], atol=1e-8)
            and np.allclose(oc.mean(), dr.loc[["H", "LE"], "common_original_mean"], atol=1e-8)
            and len(yy) == int(dr.iloc[0].n_events_after)
            and rem.case_time.nunique() == int(dr.iloc[0].n_hours_after),
        )
    # Independently evaluate the original ratio-of-block-sums bootstrap for the
    # most influential LE reference, with the documented common uniforms.
    refstamp = (
        dw.loc[dw.target.eq("LE")].sort_values("mean_change_vs_common").iloc[-1].control_time
    )
    rem = ll[ll.control_time != refstamp]
    good = rem.groupby("case_time").size()
    rem = rem[rem.case_time.isin(good[good >= 3].index)]
    ec = rem.groupby("event_id").case_time.nunique()
    rem = rem[rem.event_id.isin(ec[ec >= 3].index)]
    yy = (
        rem.groupby(["event_id", "case_time"])[["dH", "dLE"]]
        .mean()
        .groupby("event_id")
        .mean()
        .sort_index()
    )
    boot = np.zeros((2000, 2))
    for year, g in ev.loc[yy.index].groupby("year"):
        block = (g.event_end.dt.dayofyear // 14).map(lambda b: str(year) + "_" + str(b))
        bs = sorted(block.unique())
        G = len(bs)
        chunks = [yy.loc[block[block == b].index].to_numpy() for b in bs]
        U = np.random.default_rng(20261217 + year).random((2000, 64))
        draw = np.floor(U[:, :G] * G).astype(int)
        sums = np.array([x.sum(axis=0) for x in chunks])
        sizes = np.array([len(x) for x in chunks])
        boot += sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)[:, None] * (len(g) / len(yy))
    ci = np.quantile(boot, [0.025, 0.975], axis=0)
    rr = dw[dw.control_time.eq(refstamp)].set_index("target").loc[["H", "LE"]]
    check(
        window + ":whole_block_bootstrap_independent",
        np.allclose(ci, np.stack([rr.deleted_ci_low, rr.deleted_ci_high]), atol=1e-8),
    )
result = {
    "all_pass": all(x["pass"] for x in checks),
    "n_checks": len(checks),
    "checks": checks,
    "failures": [x for x in checks if not x["pass"]],
    "scope": "Separate arithmetic reconstruction; does not certify nominal coverage under few clusters or causal identification.",
}
(P / "independent_verification.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(
    json.dumps(
        {"all_pass": result["all_pass"], "n_checks": len(checks), "failures": result["failures"]}
    )
)
