"""Estimate uncertainty when events share dry reference hours."""

from pathlib import Path
import json, hashlib, sys, platform
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RES = ROOT / "results"
SEED = 20261217
REPS = 2000
OUT.mkdir(parents=True, exist_ok=True)


def save(d, name):
    d.to_csv(OUT / name, index=False, encoding="utf-8-sig", float_format="%.12g")


def js(obj, name):
    def default(x):
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        if isinstance(x, (pd.Timestamp, datetime)):
            return x.isoformat()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x).__name__)

    (OUT / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=default, allow_nan=False),
        encoding="utf-8",
    )


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


protocol = json.loads((ROOT / "protocol" / "protocol_frozen.json").read_text(encoding="utf-8"))
SOURCE = ROOT / protocol["source_path"]
src = pd.read_csv(
    SOURCE, usecols=["time_local", "H", "LE"], parse_dates=["time_local"]
).set_index("time_local")
h = pd.read_csv(RES / "event_hourly.csv", parse_dates=["time_local", "event_end"])
h = (
    h.loc[(h.year <= 2025) & h.anomaly_H.notna() & h.anomaly_LE.notna()]
    .copy()
    .sort_values(["event_id", "time_local"])
    .reset_index(drop=True)
)
h["case_id"] = np.arange(len(h))
h["block_no"] = h.event_end.dt.dayofyear // 14
h["block"] = h.year.astype(str) + "_" + h.block_no.astype(str)
w = pd.read_csv(RES / "event_window_effects.csv", parse_dates=["event_end"])
published = pd.DataFrame(
    json.loads((RES / "summary.json").read_text(encoding="utf-8"))["main_effects"]
)
slopes_old = pd.read_csv(RES / "antecedent_association.csv")
assert len(h) == 1160 and h.time_local.is_unique
links = []
for e in h.itertuples():
    for ct in e.control_dates.split("|"):
        ct = pd.Timestamp(ct)
        links.append(
            {
                "case_id": e.case_id,
                "case_time": e.time_local,
                "control_time": ct,
                "control_day": ct.normalize(),
                "event_id": e.event_id,
                "event_end": e.event_end,
                "year": e.year,
                "block_no": e.block_no,
                "block": e.block,
                "lag": e.lag,
                "distance_h": abs((e.time_local - ct).total_seconds()) / 3600,
                "dH": src.at[e.time_local, "H"] - src.at[ct, "H"],
                "dLE": src.at[e.time_local, "LE"] - src.at[ct, "LE"],
            }
        )
links = pd.DataFrame(links)
original_links = pd.read_csv(
    RES / "matched_control_links.csv", parse_dates=["case_time", "control_time"]
)
original_links = original_links[
    (original_links.qc == 3) & (original_links.case_time.dt.year <= 2025)
]
assert set(zip(links.case_time, links.control_time)) == set(
    zip(original_links.case_time, original_links.control_time)
)
assert len(links) == 5746 and links.control_time.nunique() == 1154
direct = links.groupby("case_id")[["dH", "dLE"]].mean().reindex(h.case_id)
assert np.allclose(direct.to_numpy(), h[["anomaly_H", "anomaly_LE"]], atol=2e-6, rtol=1e-8)
h[["dH", "dLE"]] = direct.to_numpy()

scope_links = {"All matched": links}
windows = {}
for window, lo, hi in [("Early", 1, 24), ("Delayed", 25, 72)]:
    valid = w[
        (w.year <= 2025)
        & w.window.eq(window.lower())
        & w.anomaly_H.notna()
        & w.anomaly_LE.notna()
    ]
    hh = h[h.lag.between(lo, hi) & h.event_id.isin(valid.event_id)].copy()
    ll = links[links.case_id.isin(hh.case_id)].copy()
    events = (
        hh.groupby("event_id")
        .agg(
            year=("year", "first"),
            event_end=("event_end", "first"),
            block=("block", "first"),
            antecedent_swc=("antecedent_swc", "first"),
            rain_mm=("rain_mm", "first"),
            n_hours=("case_id", "nunique"),
            dH=("dH", "mean"),
            dLE=("dLE", "mean"),
        )
        .sort_index()
    )
    old = valid.set_index("event_id").reindex(events.index)
    assert np.allclose(
        events[["dH", "dLE"]], old[["anomaly_H", "anomaly_LE"]], atol=2e-6, rtol=1e-8
    )
    assert (events.n_hours >= 3).all()
    ll["n_hours"] = ll.event_id.map(events.n_hours)
    ll["m_controls"] = ll.groupby("case_id").case_id.transform("size")
    ll["q"] = 1 / (ll.n_hours * ll.m_controls)
    ll["weight"] = ll.q / len(events)
    assert np.allclose(ll.groupby("event_id").weight.sum(), 1 / len(events))
    windows[window] = {"hours": hh, "links": ll, "events": events}
    scope_links[window + " supported"] = ll


def reference_details(ll):
    rows = []
    for ct, g in ll.groupby("control_time"):
        L = len(g)
        E = g.event_id.nunique()
        B = g.block.nunique()
        category = (
            "single_use"
            if L == 1
            else "within_one_event"
            if E == 1
            else "multiple_events_one_block"
            if B == 1
            else "multiple_events_cross_block"
        )
        mapping = g[["event_id", "block"]].drop_duplicates().sort_values("event_id")
        rows.append(
            {
                "control_time": ct,
                "year": ct.year,
                "links_L": L,
                "events_E": E,
                "blocks_B": B,
                "category": category,
                "early_links_all_matched": int(g.lag.between(1, 24).sum()),
                "delayed_links_all_matched": int(g.lag.between(25, 72).sum()),
                "event_ids": "|".join(mapping.event_id),
                "event_blocks": "|".join(mapping.event_id + ":" + mapping.block),
                "blocks": "|".join(sorted(g.block.unique())),
                "case_times": "|".join(t.isoformat() for t in sorted(g.case_time.unique())),
            }
        )
    return pd.DataFrame(rows)


all_details = reference_details(links)
scopes = {}
for scope, ll in scope_links.items():
    scopes[scope] = ll
    for year, g in ll.groupby("year"):
        scopes[scope + " " + str(year)] = g
reuse_summary = []
freq = []
classification = []
for scope, ll in scopes.items():
    z = reference_details(ll)
    cross = z[(z.events_E >= 2) & (z.blocks_B >= 2)]
    multi = z[z.events_E >= 2]
    involved = ll[ll.control_time.isin(cross.control_time)]
    reuse_summary.append(
        {
            "scope": scope,
            "n_events": ll.event_id.nunique(),
            "n_case_hours": ll.case_id.nunique(),
            "n_links": len(ll),
            "n_references": len(z),
            "multi_event_references": len(multi),
            "cross_block_references": len(cross),
            "cross_block_percent": 100 * len(cross) / len(z),
            "cross_among_multi_percent": 100 * len(cross) / len(multi) if len(multi) else None,
            "involved_events": involved.event_id.nunique(),
            "involved_event_percent": 100 * involved.event_id.nunique() / ll.event_id.nunique(),
            "cross_reference_links": len(involved),
            "cross_link_percent": 100 * len(involved) / len(ll),
            "max_links": int(z.links_L.max()),
            "max_events": int(z.events_E.max()),
            "max_blocks": int(z.blocks_B.max()),
        }
    )
    for (E, B), g in z.groupby(["events_E", "blocks_B"]):
        freq.append(
            {
                "scope": scope,
                "events_E": E,
                "blocks_B": B,
                "n_references": len(g),
                "denominator": len(z),
                "percent": 100 * len(g) / len(z),
            }
        )
    for category in [
        "single_use",
        "within_one_event",
        "multiple_events_one_block",
        "multiple_events_cross_block",
    ]:
        n = int(z.category.eq(category).sum())
        classification.append(
            {
                "scope": scope,
                "category": category,
                "n": n,
                "denominator": len(z),
                "percent": 100 * n / len(z),
            }
        )
save(pd.DataFrame(reuse_summary), "reuse_summary.csv")
save(pd.DataFrame(freq), "reuse_E_by_B_frequency.csv")
save(pd.DataFrame(classification), "reuse_categories.csv")
for window, a in windows.items():
    z = reference_details(a["links"]).set_index("control_time")
    for col in ["links_L", "events_E", "blocks_B"]:
        all_details[window.lower() + "_supported_" + col] = (
            all_details.control_time.map(z[col]).fillna(0).astype(int)
        )
save(all_details, "Data_S1_reference_reuse.csv")
save(links, "Data_S1_original_match_links.csv")

# Fixed year weights, whole occupied event blocks, common random draws for every
# deletion/assignment comparison. Different support masks reuse the same uniforms.
UNIFORM = {y: np.random.default_rng(SEED + y).random((REPS, 64)) for y in [2023, 2024, 2025]}


def boot_matrix(events, group_col="block"):
    n = len(events)
    out = np.zeros((REPS, n))
    for year, yy in events.groupby("year"):
        groups = sorted(yy[group_col].unique())
        G = len(groups)
        pick = np.floor(UNIFORM[int(year)][:, :G] * G).astype(int)
        counts = np.stack([(pick == j).sum(axis=1) for j in range(G)], axis=1)
        loc = events.index.get_indexer(yy.index)
        gi = pd.Categorical(yy[group_col], categories=groups).codes
        ec = counts[:, gi]
        out[:, loc] = ec / ec.sum(axis=1)[:, None] * (len(yy) / n)
    assert np.allclose(out.sum(axis=1), 1)
    return out


def boot_stats(events, values=None, group_col="block"):
    vals = events[["dH", "dLE"]].to_numpy() if values is None else np.asarray(values)
    draws = boot_matrix(events, group_col) @ vals
    ci = np.quantile(draws, [0.025, 0.975], axis=0)
    return {"mean": vals.mean(axis=0), "low": ci[0], "high": ci[1], "width": ci[1] - ci[0]}


def meat(scores, ll, cols):
    """Stratified CR1: sum_y G_y/(G_y-1) sum_g S_yg S_yg'."""
    score = pd.DataFrame(scores, index=ll.index)
    out = np.zeros((scores.shape[1], scores.shape[1]))
    counts = {}
    maxmass = 0
    for year, yy in ll.groupby("year"):
        keys = [yy[c] for c in cols]
        grouped = score.loc[yy.index].groupby(keys, sort=True).sum().to_numpy()
        G = len(grouped)
        counts[int(year)] = G
        if G < 2:
            raise ValueError("Fewer than two groups in covariance term")
        out += G / (G - 1) * (grouped.T @ grouped)
        masses = yy.groupby(cols).weight.sum()
        maxmass = max(maxmass, float(masses.max()))
    return out, counts, maxmass


ci_rows = []
cov_rows = []
slope_rows = []
group_rows = []
for window, a in windows.items():
    ll = a["links"]
    ev = a["events"]
    N = len(ev)
    yearly = ev.groupby("year")[["dH", "dLE"]].mean()
    centered = ll[["dH", "dLE"]].to_numpy() - yearly.reindex(ll.year).to_numpy()
    scores = ll.weight.to_numpy()[:, None] * centered
    VB, gB, mB = meat(scores, ll, ["block"])
    VR, gR, mR = meat(scores, ll, ["control_time"])
    VI, gI, mI = meat(scores, ll, ["block", "control_time"])
    VD, gD, mD = meat(scores, ll, ["control_day"])
    VID, gID, mID = meat(scores, ll, ["block", "control_day"])
    VC = VB + VR - VI
    VCD = VB + VD - VID
    df = min(sum(gB.values()), sum(gR.values())) - 1
    tcrit = student_t.ppf(0.975, df)
    for name, groups, mass in [
        ("Event block", gB, mB),
        ("Reference timestamp", gR, mR),
        ("Block x timestamp", gI, mI),
        ("Reference day", gD, mD),
    ]:
        group_rows.append(
            {
                "window": window,
                "dimension": name,
                "groups_2023": groups[2023],
                "groups_2024": groups[2024],
                "groups_2025": groups[2025],
                "groups_total": sum(groups.values()),
                "largest_total_weight": mass,
            }
        )
    for j, target in enumerate(["H", "LE"]):
        old = published[
            (published.period == "main")
            & (published.window == window.lower())
            & (published.variable == "anomaly_" + target)
        ].iloc[0]
        mu = float(np.sum(ll.weight * ll["d" + target]))
        assert abs(mu - old["mean"]) < 2e-6
        assert abs(mu - ev["d" + target].mean()) < 1e-10
        WA = float(old.ci_high - old.ci_low)
        WB = 2 * tcrit * np.sqrt(VB[j, j])
        WC = 2 * tcrit * np.sqrt(VC[j, j]) if VC[j, j] > 0 else None
        for method, var in [("A", None), ("B", VB[j, j]), ("C", VC[j, j]), ("C_day", VCD[j, j])]:
            if method == "A":
                low, high = float(old.ci_low), float(old.ci_high)
            elif var > 0:
                low, high = mu - tcrit * np.sqrt(var), mu + tcrit * np.sqrt(var)
            else:
                low = high = None
            width = high - low if low is not None else None
            ci_rows.append(
                {
                    "window": window,
                    "target": target,
                    "method": method,
                    "n_events": N,
                    "n_case_hours": len(a["hours"]),
                    "n_references": ll.control_time.nunique(),
                    "n_links": len(ll),
                    "mean": mu,
                    "ci_low": low,
                    "ci_high": high,
                    "width": width,
                    "width_ratio_A": width / WA if width else None,
                    "width_change_percent_A": 100 * (width / WA - 1) if width else None,
                    "width_ratio_B": width / WB if width else None,
                    "variance": float(var) if var is not None else None,
                    "t_df": df if method != "A" else None,
                    "t_critical": float(tcrit) if method != "A" else None,
                    "interval_valid_as_working_approximation": bool(low is not None),
                }
            )
        cov_rows.append(
            {
                "estimand": "mean",
                "window": window,
                "target": target,
                "event_block_variance": VB[j, j],
                "reference_variance": VR[j, j],
                "intersection_variance": VI[j, j],
                "two_way_variance": VC[j, j],
                "reference_day_variance": VD[j, j],
                "intersection_day_variance": VID[j, j],
                "two_way_reference_day_variance": VCD[j, j],
            }
        )
    if window == "Delayed":
        X = np.column_stack(
            [
                np.ones(len(ll)),
                ll.event_id.map(ev.antecedent_swc),
                np.log1p(ll.event_id.map(ev.rain_mm)),
                ll.year.eq(2024),
                ll.year.eq(2025),
            ]
        ).astype(float)
        Q = ll.q.to_numpy()
        D = ll[["dH", "dLE"]].to_numpy()
        bread = np.linalg.inv(X.T @ (Q[:, None] * X))
        beta = bread @ (X.T @ (Q[:, None] * D))
        EX = np.column_stack(
            [
                np.ones(N),
                ev.antecedent_swc,
                np.log1p(ev.rain_mm),
                ev.year.eq(2024),
                ev.year.eq(2025),
            ]
        ).astype(float)
        eb = np.linalg.lstsq(EX, ev[["dH", "dLE"]].to_numpy(), rcond=None)[0]
        assert np.allclose(beta, eb, atol=1e-7)
        for j, target in enumerate(["H", "LE"]):
            ss = (Q * (D[:, j] - X @ beta[:, j]))[:, None] * X
            MB, _, _ = meat(ss, ll, ["block"])
            MR, _, _ = meat(ss, ll, ["control_time"])
            MI, _, _ = meat(ss, ll, ["block", "control_time"])
            CB = bread @ MB @ bread
            CC = bread @ (MB + MR - MI) @ bread
            old = slopes_old[
                (slopes_old.window == "delayed") & (slopes_old.variable == "anomaly_" + target)
            ].iloc[0]
            estimate = float(beta[1, j] * 0.01)
            assert abs(estimate - old["coefficient_per_0.01_swc"]) < 1e-6
            WA = old.ci_high - old.ci_low
            for method, COV in [("A", None), ("B", CB), ("C", CC)]:
                v = float(COV[1, 1] * 0.0001) if COV is not None else None
                if method == "A":
                    low, high = float(old.ci_low), float(old.ci_high)
                elif v > 0:
                    low, high = estimate - tcrit * np.sqrt(v), estimate + tcrit * np.sqrt(v)
                else:
                    low = high = None
                width = high - low if low is not None else None
                slope_rows.append(
                    {
                        "window": window,
                        "target": target,
                        "method": method,
                        "n_events": N,
                        "estimate_per_0.01_swc": estimate,
                        "ci_low": low,
                        "ci_high": high,
                        "width": width,
                        "width_ratio_A": width / WA if width else None,
                        "t_df": df if method != "A" else None,
                        "variance": v,
                        "covariance_min_eigenvalue": float(np.linalg.eigvalsh(COV).min())
                        if COV is not None
                        else None,
                    }
                )
            cov_rows.append(
                {
                    "estimand": "SWC slope per0.01",
                    "window": window,
                    "target": target,
                    "event_block_variance": float(CB[1, 1] * 0.0001),
                    "reference_variance": float((bread @ MR @ bread)[1, 1] * 0.0001),
                    "intersection_variance": float((bread @ MI @ bread)[1, 1] * 0.0001),
                    "two_way_variance": float(CC[1, 1] * 0.0001),
                }
            )
save(pd.DataFrame(ci_rows), "ABC_mean_intervals.csv")
save(pd.DataFrame(slope_rows), "ABC_delayed_SWC_slopes.csv")
save(pd.DataFrame(cov_rows), "variance_components.csv")
save(pd.DataFrame(group_rows), "cluster_counts_and_weights.csv")
print(
    "ABC",
    json.dumps(
        [x for x in ci_rows if x["window"] == "Delayed" and x["method"] in ["A", "B", "C"]],
        default=str,
    ),
    flush=True,
)

# Connected components retain each original block intact. Numerical component
# intervals are diagnostics only when there are <=3 components in any year or a
# component contains over half a year's events; these are disclosure flags, not
# universal statistical cutoffs or a claim of independent components.
conn = []
conn_intervals = []
for window, a in windows.items():
    ll = a["links"]
    ev = a["events"].copy()
    labels = {}
    for year, ee in ev.groupby("year"):
        bs = sorted(ee.block.unique())
        parent = {b: b for b in bs}

        def find(b):
            while parent[b] != b:
                b = parent[b]
            return b

        for _, rr in ll[ll.year == year].groupby("control_time"):
            bb = sorted(rr.block.unique())
            for b in bb[1:]:
                parent[find(b)] = find(bb[0])
        comps = {}
        for b in bs:
            comps.setdefault(find(b), []).append(b)
        for j, blocks in enumerate(sorted(comps.values()), 1):
            selected = ee[ee.block.isin(blocks)]
            label = f"{year}_component{j}"
            labels.update({b: label for b in blocks})
            conn.append(
                {
                    "window": window,
                    "year": int(year),
                    "component": label,
                    "n_components_year": len(comps),
                    "n_original_blocks_year": len(bs),
                    "n_blocks_component": len(blocks),
                    "n_events_component": len(selected),
                    "n_events_year": len(ee),
                    "fraction_events_year": len(selected) / len(ee),
                    "blocks": "|".join(blocks),
                    "event_ids": "|".join(selected.index),
                    "informative_bootstrap": bool(
                        len(comps) > 3 and len(selected) / len(ee) <= 0.5
                    ),
                }
            )
    ev["component"] = ev.block.map(labels)
    s = boot_stats(ev, group_col="component")
    for j, target in enumerate(["H", "LE"]):
        conn_intervals.append(
            {
                "window": window,
                "target": target,
                "mean": s["mean"][j],
                "ci_low_diagnostic_only": s["low"][j],
                "ci_high_diagnostic_only": s["high"][j],
                "width_diagnostic_only": s["width"][j],
                "inferential_use": False,
                "reason": "Very few highly unequal connected components within each year; numerical resampling cannot establish reliable nominal coverage.",
            }
        )
save(pd.DataFrame(conn), "connected_components.csv")
save(pd.DataFrame(conn_intervals), "connected_component_resampling_diagnostic.csv")

# Fallback ownership is set once from the full main matched pool, using no flux
# magnitudes: minimum case-reference distance, earlier event end, event ID.
owner = (
    links.sort_values(["control_time", "distance_h", "event_end", "event_id", "case_time"])
    .drop_duplicates("control_time")
    .set_index("control_time")
    .block
)
owned = links[links.block.eq(links.control_time.map(owner))].copy()
assert owned.groupby("control_time").block.nunique().max() == 1
save(owner.rename("assigned_block").reset_index(), "unique_block_reference_assignment.csv")
fallback = []
fallback_events = []
for window, a in windows.items():
    ev = a["events"]
    hh = a["hours"]
    ll = a["links"]
    kept = owned[owned.case_id.isin(hh.case_id)]
    valid_cases = kept.groupby("case_id").size()
    valid_cases = valid_cases[valid_cases >= 3].index
    kept = kept[kept.case_id.isin(valid_cases)]
    nh = kept.groupby("event_id").case_id.nunique()
    valid_events = nh[nh >= 3].index
    kept = kept[kept.event_id.isin(valid_events)]
    ids = kept.case_id.unique()
    common = hh[hh.case_id.isin(ids)].copy()
    base = ev.loc[valid_events].copy().sort_index()
    original = common.groupby("event_id")[["dH", "dLE"]].mean().reindex(base.index)
    restricted = (
        kept.groupby(["event_id", "case_id"])[["dH", "dLE"]]
        .mean()
        .groupby("event_id")
        .mean()
        .reindex(base.index)
    )
    original_links_common = ll[ll.case_id.isin(ids)]
    for name, Y, ml in [
        ("Original references / common support", original, original_links_common),
        ("Unique-block references / common support", restricted, kept),
    ]:
        st = boot_stats(base, Y.to_numpy())
        for j, target in enumerate(["H", "LE"]):
            fallback.append(
                {
                    "window": window,
                    "reference_scheme": name,
                    "target": target,
                    "n_events": len(base),
                    "n_case_hours": len(ids),
                    "n_references": ml.control_time.nunique(),
                    "n_links": len(ml),
                    "events_lost": len(ev) - len(base),
                    "hours_lost": len(hh) - len(ids),
                    "n_blocks": base.block.nunique(),
                    "mean": st["mean"][j],
                    "ci_low": st["low"][j],
                    "ci_high": st["high"][j],
                    "width": st["width"][j],
                }
            )
    for eid in base.index:
        fallback_events.append(
            {
                "window": window,
                "event_id": eid,
                "common_hours": int((common.event_id == eid).sum()),
                "original_H": original.at[eid, "dH"],
                "original_LE": original.at[eid, "dLE"],
                "restricted_H": restricted.at[eid, "dH"],
                "restricted_LE": restricted.at[eid, "dLE"],
            }
        )
save(pd.DataFrame(fallback), "unique_block_assignment_common_support.csv")
save(pd.DataFrame(fallback_events), "unique_block_assignment_event_means.csv")

# Delete every globally cross-block reference, recompute reference means, then
# enforce >=3 references/hour and >=3 supported hours/event. Vectorize over all
# deletions and group by retained-event mask for whole-block bootstrap matrices.
crossrefs = list(all_details.loc[all_details.blocks_B >= 2, "control_time"])
delete_rows = []
for window, a in windows.items():
    hh = a["hours"].reset_index(drop=True)
    ev = a["events"]
    ll = a["links"]
    K = len(crossrefs)
    E = len(ev)
    T = len(hh)
    casepos = {c: i for i, c in enumerate(hh.case_id)}
    refpos = {c: i for i, c in enumerate(crossrefs)}
    incidence = np.zeros((T, K))
    for row in ll[ll.control_time.isin(crossrefs)].itertuples():
        incidence[casepos[row.case_id], refpos[row.control_time]] = 1
    counts = ll.groupby("case_id").size().reindex(hh.case_id).to_numpy(float)
    mnew = counts[:, None] - incidence
    valid = mnew >= 3
    ei = ev.index.get_indexer(hh.event_id)
    eventmat = np.zeros((E, T))
    eventmat[ei, np.arange(T)] = 1
    en = eventmat @ valid
    emask = en >= 3
    originalY = hh[["dH", "dLE"]].to_numpy()
    caseY = src.loc[hh.time_local, ["H", "LE"]].to_numpy()
    controlY = src.loc[crossrefs, ["H", "LE"]].to_numpy()
    sums = (caseY - originalY) * counts[:, None]
    means = np.zeros((E, K, 2))
    commonmeans = np.zeros((E, K, 2))
    for j in range(2):
        new = caseY[:, j, None] - (sums[:, j, None] - incidence * controlY[:, j][None, :]) / mnew
        means[:, :, j] = (eventmat @ np.where(valid, new, 0)) / np.maximum(en, 1)
        commonmeans[:, :, j] = (
            eventmat @ np.where(valid, originalY[:, j, None], 0)
        ) / np.maximum(en, 1)
    groups = {}
    for k in range(K):
        groups.setdefault(tuple(np.flatnonzero(emask[:, k])), []).append(k)
    full = boot_stats(ev)
    for retained, kk in groups.items():
        ids = list(retained)
        bb = ev.iloc[ids]
        W = boot_matrix(bb)
        Y = means[np.ix_(ids, kk, [0, 1])]
        Y0 = commonmeans[np.ix_(ids, kk, [0, 1])]
        draws = (W @ Y.reshape(len(ids), -1)).reshape(REPS, len(kk), 2)
        draws0 = (W @ Y0.reshape(len(ids), -1)).reshape(REPS, len(kk), 2)
        ci = np.quantile(draws, [0.025, 0.975], axis=0)
        ci0 = np.quantile(draws0, [0.025, 0.975], axis=0)
        point = Y.mean(axis=0)
        point0 = Y0.mean(axis=0)
        for ix, k in enumerate(kk):
            ref = crossrefs[k]
            rr = all_details[all_details.control_time.eq(ref)].iloc[0]
            windowlinks = ll[ll.control_time.eq(ref)]
            remaininghours = int(en[ids, k].sum())
            for j, target in enumerate(["H", "LE"]):
                width = ci[1, ix, j] - ci[0, ix, j]
                width0 = ci0[1, ix, j] - ci0[0, ix, j]
                delete_rows.append(
                    {
                        "control_time": ref,
                        "year": ref.year,
                        "window": window,
                        "target": target,
                        "global_events_E": int(rr.events_E),
                        "global_blocks_B": int(rr.blocks_B),
                        "window_events_E": windowlinks.event_id.nunique(),
                        "window_blocks_B": windowlinks.block.nunique(),
                        "window_links_removed": len(windowlinks),
                        "n_events_after": len(ids),
                        "n_hours_after": remaininghours,
                        "events_lost": len(ev) - len(ids),
                        "hours_lost": len(hh) - remaininghours,
                        "n_blocks_after": bb.block.nunique(),
                        "full_fixed_bootstrap_mean": float(full["mean"][j]),
                        "full_fixed_bootstrap_width": float(full["width"][j]),
                        "common_original_mean": point0[ix, j],
                        "common_original_ci_low": ci0[0, ix, j],
                        "common_original_ci_high": ci0[1, ix, j],
                        "common_original_width": width0,
                        "deleted_mean": point[ix, j],
                        "deleted_ci_low": ci[0, ix, j],
                        "deleted_ci_high": ci[1, ix, j],
                        "deleted_width": width,
                        "mean_change_vs_common": point[ix, j] - point0[ix, j],
                        "mean_change_vs_full": point[ix, j] - full["mean"][j],
                        "width_ratio_vs_common": width / width0,
                        "width_ratio_vs_full": width / full["width"][j],
                        "width_change_percent_vs_common": 100 * (width / width0 - 1),
                        "ci_crosses_zero": bool(ci[0, ix, j] <= 0 <= ci[1, ix, j]),
                    }
                )
deletions = pd.DataFrame(delete_rows)
save(deletions, "Data_S1_delete_each_cross_block_reference.csv")
wide = all_details.copy()
for (window, target), z in deletions.groupby(["window", "target"]):
    z = z.set_index("control_time")
    for col in [
        "n_events_after",
        "n_hours_after",
        "events_lost",
        "hours_lost",
        "common_original_mean",
        "common_original_width",
        "deleted_mean",
        "deleted_ci_low",
        "deleted_ci_high",
        "deleted_width",
        "mean_change_vs_common",
        "width_ratio_vs_common",
    ]:
        wide[window.lower() + "_" + target + "_" + col] = wide.control_time.map(z[col])
save(wide, "Data_S1_reference_reuse_and_deletion.csv")
delete_summary = []
for (window, target), z in deletions.groupby(["window", "target"]):
    delete_summary.append(
        {
            "window": window,
            "target": target,
            "n_global_cross_reference_deletions": len(z),
            "n_references_used_in_window": int(z.window_links_removed.gt(0).sum()),
            "n_support_loss_deletions": int((z.hours_lost.gt(0) | z.events_lost.gt(0)).sum()),
            "max_events_lost": int(z.events_lost.max()),
            "max_hours_lost": int(z.hours_lost.max()),
            "min_estimate": float(z.deleted_mean.min()),
            "max_estimate": float(z.deleted_mean.max()),
            "min_change_vs_common": float(z.mean_change_vs_common.min()),
            "max_change_vs_common": float(z.mean_change_vs_common.max()),
            "min_width_ratio_vs_common": float(z.width_ratio_vs_common.min()),
            "max_width_ratio_vs_common": float(z.width_ratio_vs_common.max()),
            "n_intervals_crossing_zero": int(z.ci_crosses_zero.sum()),
        }
    )
save(pd.DataFrame(delete_summary), "deletion_influence_summary.csv")


def fmt(x, d=3):
    return f"{x:.{d}f}"


def CI(lo, hi):
    return f"[{lo:.3f}, {hi:.3f}]" if lo is not None else "Not estimable"


tables = []
tables.append(
    {
        "caption": "Table S16. Panel A. Reference reuse by analysis population and year.",
        "headers": [
            "Population",
            "Events",
            "Case hours",
            "Links",
            "References",
            "Cross-block refs",
            "Cross-block (%)",
        ],
        "rows": [
            [
                r["scope"],
                r["n_events"],
                r["n_case_hours"],
                r["n_links"],
                r["n_references"],
                r["cross_block_references"],
                fmt(r["cross_block_percent"], 2),
            ]
            for r in reuse_summary
        ],
        "note": "A cross-block reference has at least two distinct events and two distinct original event-end blocks. Blocks are (year, floor(day-of-year/14)). The early and delayed supported populations require at least three matched hours per event; these populations need not partition all 1160 matched hours. Percentages use each row’s distinct-reference denominator. Windows and years must not be added to recover the overall distinct-reference denominator.",
    }
)
cats = pd.DataFrame(classification)
tables.append(
    {
        "caption": "Table S16. Panel B. Mutually exclusive reference-use categories.",
        "headers": [
            "Population",
            "Single use",
            "One event, repeated",
            "Multiple events, one block",
            "Multiple events, cross-block",
            "Total refs",
        ],
        "rows": [
            [s]
            + [
                f"{int(cats[(cats.scope == s) & (cats.category == c)].iloc[0]['n'])} ({cats[(cats.scope == s) & (cats.category == c)].iloc[0]['percent']:.1f}%)"
                for c in [
                    "single_use",
                    "within_one_event",
                    "multiple_events_one_block",
                    "multiple_events_cross_block",
                ]
            ]
            + [int(cats[cats.scope == s].iloc[0].denominator)]
            for s in scopes
        ],
        "note": "Links are distinct case/reference pairs; a repeated link count is not a distinct-event count. Counts in each row sum to the distinct-reference denominator.",
    }
)
f = pd.DataFrame(freq)
matrix_rows = []
for (scope, E), g in f.groupby(["scope", "events_E"], sort=False):
    den = int(g.denominator.iloc[0])
    cells = []
    for B in [1, 2, 3, 4]:
        n = int(g.loc[g.blocks_B.eq(B), "n_references"].sum())
        cells.append(f"{n} ({100 * n / den:.2f}%)")
    n = int(g.n_references.sum())
    matrix_rows.append([scope, int(E)] + cells + [f"{n} ({100 * n / den:.2f}%)"])
tables.append(
    {
        "caption": "Table S16. Panel C. Joint distribution of distinct events E and original blocks B per reference timestamp.",
        "headers": ["Population", "E", "B = 1", "B = 2", "B = 3", "B = 4", "Row total"],
        "rows": matrix_rows,
        "note": "Cells give reference count (percentage of all distinct references in the population, not percentage within E). Denominators are in Panel A. Only E values present in each population are listed; omitted E rows contain zero counts. Each timestamp contributes once within each population; overlapping populations are not additive. The long-form exact counts and full timestamp membership are in Data S1 and reuse_E_by_B_frequency.csv.",
    }
)
primary = [r for r in ci_rows if r["method"] in ["A", "B", "C"]]
tables.append(
    {
        "caption": "Table S17. Panel A. Fixed-sample interval comparison for mean matched flux differences.",
        "headers": ["Window", "Flux", "Method", "Events", "Estimate", "95% interval", "Width"],
        "rows": [
            [
                r["window"],
                r["target"],
                r["method"],
                r["n_events"],
                fmt(r["mean"]),
                CI(r["ci_low"], r["ci_high"]),
                fmt(r["width"]) if r["width"] else "Not estimable",
            ]
            for r in primary
        ],
        "note": "Units are W m−2. A: original Table S4 within-year 14-day event-block percentile interval (2000 replicates). B: one-way event-block CR1 interval. C: two-way event-block/reference-timestamp CR1 inclusion–exclusion interval. B and C have identical events, hours, matches and event-equal estimates. Year-centered mean scores are combined using the original year event shares; finite-group corrections G/(G−1) are applied within each year for each covariance term. B and C both use t with min(total event blocks, total reference timestamps)−1 degrees of freedom. These are working approximations conditional on the fixed matching design.",
    }
)
tables.append(
    {
        "caption": "Table S17. Panel B. Interval width changes on identical support.",
        "headers": [
            "Window",
            "Flux",
            "Method",
            "Width",
            "W / W_A",
            "Change from A (%)",
            "W / W_B",
        ],
        "rows": [
            [
                r["window"],
                r["target"],
                r["method"],
                fmt(r["width"]),
                fmt(r["width_ratio_A"]),
                fmt(r["width_change_percent_A"], 2),
                fmt(r["width_ratio_B"]) if r["method"] == "C" else "—",
            ]
            for r in primary
            if r["width"] is not None
        ],
        "note": "Ratios were calculated from unrounded endpoints. C/B isolates adding the shared-reference dimension within the same covariance/critical-value framework; C/A also includes the change from percentile bootstrap to a cluster-variance approximation.",
    }
)
tables.append(
    {
        "caption": "Table S17. Panel C. Numbers and weight concentration of covariance groups.",
        "headers": [
            "Window",
            "Dimension",
            "2023",
            "2024",
            "2025",
            "Total groups",
            "Max total weight",
        ],
        "rows": [
            [
                r["window"],
                r["dimension"],
                r["groups_2023"],
                r["groups_2024"],
                r["groups_2025"],
                r["groups_total"],
                fmt(r["largest_total_weight"], 4),
            ]
            for r in group_rows
        ],
        "note": "Largest total weight sums the fixed link weights 1/(N n_i m_it) over a group. Reference-day grouping is a separate dependence diagnostic; it is not method C.",
    }
)
tables.append(
    {
        "caption": "Table S17. Panel D. Exploratory delayed antecedent-moisture slopes.",
        "headers": [
            "Flux",
            "Method",
            "Events",
            "Slope per 0.01 SWC",
            "95% interval",
            "Width",
            "W / W_A",
        ],
        "rows": [
            [
                r["target"],
                r["method"],
                r["n_events"],
                fmt(r["estimate_per_0.01_swc"]),
                CI(r["ci_low"], r["ci_high"]),
                fmt(r["width"]),
                fmt(r["width_ratio_A"]),
            ]
            for r in slope_rows
            if r["width"] is not None
        ],
        "note": "Units are W m−2 per 0.01 m3 m−3 antecedent SWC. Each original event-level regression includes antecedent SWC, log(1 + event rainfall), and year indicators. Link weights 1/(n_i m_it) reproduce the same event-level coefficient; covariance uses weighted regression scores and the same grouping corrections as the mean analysis. A is the original Table S8 percentile interval. No causal or multiplicity-adjusted interpretation is implied.",
    }
)
connsummary = []
for (window, year), g in pd.DataFrame(conn).groupby(["window", "year"]):
    connsummary.append(
        {
            "window": window,
            "year": int(year),
            "original_blocks": int(g.n_original_blocks_year.iloc[0]),
            "components": len(g),
            "events_per_component": " / ".join(map(str, g.n_events_component)),
            "largest_event_share": float(g.fraction_events_year.max()),
            "interpretation": "Too few / unequal components",
        }
    )
tables.append(
    {
        "caption": "Table S17. Panel E. Connectivity of original event blocks through shared references.",
        "headers": [
            "Window",
            "Year",
            "Original blocks",
            "Components",
            "Events per component",
            "Largest share (%)",
            "Assessment",
        ],
        "rows": [
            [
                r["window"],
                r["year"],
                r["original_blocks"],
                r["components"],
                r["events_per_component"],
                fmt(100 * r["largest_event_share"], 1),
                r["interpretation"],
            ]
            for r in connsummary
        ],
        "note": "A graph edge joins two original blocks sharing any exact reference timestamp. Connected-component resampling is disclosed as a diagnostic, not a reliable additional 95% interval: very few unequal components remain within years. Connectivity alone does not establish independence between components.",
    }
)
tables.append(
    {
        "caption": "Table S17. Panel F. Unique-block reference assignment on common event/hour support.",
        "headers": [
            "Window",
            "Flux",
            "References",
            "Events",
            "Hours",
            "Estimate",
            "95% interval",
        ],
        "rows": [
            [
                r["window"],
                r["target"],
                "Original" if r["reference_scheme"].startswith("Original") else "Unique block",
                r["n_events"],
                r["n_case_hours"],
                fmt(r["mean"]),
                CI(r["ci_low"], r["ci_high"]),
            ]
            for r in fallback
        ],
        "note": "Each reference is assigned once using the shortest case/reference calendar distance, then earlier event end, then event ID. Only originally matched references are retained. At least three references/hour and three hours/event are still required. Original and restricted-reference estimates use exactly the same surviving events and hours, with shared whole-block bootstrap draws (2000 replicates). This restriction changes reference composition and sample support; its difference is not a pure estimate of variance inflation caused by reuse.",
    }
)
tables.append(
    {
        "caption": "Table S17. Panel G. Delete-one-cross-block-reference influence diagnostics.",
        "headers": [
            "Window",
            "Flux",
            "Deletions",
            "Support-loss cases",
            "Mean change range",
            "Width ratio range",
            "Intervals spanning zero",
        ],
        "rows": [
            [
                r["window"],
                r["target"],
                r["n_global_cross_reference_deletions"],
                r["n_support_loss_deletions"],
                f"[{r['min_change_vs_common']:.3f}, {r['max_change_vs_common']:.3f}]",
                f"[{r['min_width_ratio_vs_common']:.3f}, {r['max_width_ratio_vs_common']:.3f}]",
                r["n_intervals_crossing_zero"],
            ]
            for r in delete_summary
        ],
        "note": "Each globally cross-block reference is deleted separately. Remaining reference means and the original support thresholds are recomputed. Changes and width ratios compare with original references on exactly the retained events and hours. Draws resample intact event blocks with common random numbers; no links or individual hours are independently resampled. These are influence diagnostics and do not replace method C.",
    }
)
tables.append(
    {
        "caption": "Table S17. Panel H. Additional reference-day grouping diagnostic.",
        "headers": ["Window", "Flux", "Estimate", "95% interval", "Width", "W / W_A", "W / W_B"],
        "rows": [
            [
                r["window"],
                r["target"],
                fmt(r["mean"]),
                CI(r["ci_low"], r["ci_high"]),
                fmt(r["width"]),
                fmt(r["width_ratio_A"]),
                fmt(r["width_ratio_B"]),
            ]
            for r in ci_rows
            if r["method"] == "C_day" and r["width"] is not None
        ],
        "note": "This diagnostic replaces exact reference timestamps with Beijing calendar dates in the second clustering dimension, with the same event blocks and year-centered score calculation. It may capture additional dependence between reference hours on the same day, but not all serial dependence.",
    }
)
assert all(
    len(t["headers"]) <= 7 and all(len(row) == len(t["headers"]) for row in t["rows"])
    for t in tables
)
js({"tables": tables}, "tables_S16_S17.json")
js(
    {
        "figure": "Figure S2",
        "data": primary,
        "caption": "Fixed-matching interval sensitivity for early and delayed H and LE differences. A denotes the original within-year 14-day event-block percentile interval; B denotes the one-way event-block cluster interval; C denotes the two-way event-block/reference-timestamp cluster interval. Points are the same event-equal estimates. B and C share the covariance corrections and t critical value. Intervals are conditional working approximations; fixed matching and residual serial-dependence limitations remain.",
        "x_unit": "W m-2",
        "suggested_panels": ["Early H", "Early LE", "Delayed H", "Delayed LE"],
        "use_common_x_axis": True,
    },
    "figure_S2_exact_data.json",
)
inputs = [
    RES / n
    for n in [
        "event_hourly.csv",
        "event_window_effects.csv",
        "matched_control_links.csv",
        "effect_summary.csv",
        "summary.json",
        "antecedent_association.csv",
    ]
] + [ROOT / "analysis" / "analyze_paper6.py", ROOT / "protocol" / "protocol_frozen.json", SOURCE]
audit = {
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "source_files_read_only": True,
    "input_hashes": {p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
    "script_sha256": sha(Path(__file__)),
    "runtime": {
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
    },
    "checks": {
        "original_1160_5746_1154_18": len(h) == 1160
        and len(links) == 5746
        and len(all_details) == 1154
        and all_details.links_L.max() == 18,
        "all_link_pairs_equal_original": True,
        "hourly_and_event_means_reproduced": True,
        "ABC_identical_estimates": True,
        "slopes_equal_original_event_OLS": True,
        "fallback_no_cross_block_reuse": True,
        "deletion_bootstrap_resamples_whole_blocks": True,
        "common_samples_used_for_fallback_and_deletion": True,
    },
    "seed": SEED,
    "bootstrap_replicates": REPS,
    "original_A_source": "effect_summary.csv main early/delayed, not sensitivities.csv",
    "covariance_corrections": "Within each year and each dimension/intersection: G_y/(G_y-1); no link-count residual-df correction. Mean scores centered at each year event-equal mean; regression scores use fitted residuals with year indicators, with no additional ad hoc score centering.",
    "critical_value": "Same t critical for B and C: df=min(total original event blocks,total exact reference timestamps)-1.",
    "negative_variances_repaired": False,
    "component_intervals_inferential_use": False,
    "reuse_summary": reuse_summary,
    "connectivity": connsummary,
    "deletion_summary": delete_summary,
    "limitations": [
        "Conditional on fixed selected events and matches; selection/model-fitting uncertainty not fully propagated.",
        "Different nearby reference timestamps can remain dependent; reference-day diagnostic is partial only.",
        "Few original blocks and highly unequal connected components limit nominal coverage.",
        "Delete-one checks address influence of individual references, not the joint dependence of all reused references.",
        "Unique-block assignment changes reference composition and surviving population; compare only common support.",
    ],
}
js(audit, "audit_and_summary.json")
print(
    "DONE",
    json.dumps(
        {
            "reuse": reuse_summary[0],
            "connectivity": connsummary,
            "slopes": slope_rows,
            "deletion_summary": delete_summary,
        },
        default=str,
    ),
    flush=True,
)
