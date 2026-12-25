from pathlib import Path
import pandas as pd, numpy as np, json

# Point estimates and cluster variance from a separate long-format expansion of the selected references.
w = Path(__file__).resolve().parents[1]
p = w.parent
h = pd.read_csv(p / "results/event_hourly.csv", parse_dates=["event_end", "time_local"])
h = h.loc[h.period.eq("main") & h.n_controls.notna()].copy()
h["block"] = h.event_end.dt.year * 100 + h.event_end.dt.dayofyear // 14
h["window"] = np.where(h.lag > 24, "delayed", "early")
h["n"] = h.groupby(["event_id", "window"]).event_id.transform("size")
assert len(h) == 1160 and h.n.min() >= 3
z = pd.read_csv(
    p / "data/source_hourly_research_table.csv.gz", parse_dates=["time_local"]
).set_index("time_local")
z["R"] = (
    sum(
        m * z[t].where(z["qc_" + t] == 0)
        for t, m in zip(["Rsd", "Rsu", "Rld", "Rlu"], [1, -1, 1, -1])
    )
    - z.G
    - z.H
    - z.LE
)
h["R"] = z.R.reindex(h.time_local).values
m = h.assign(ref=h.control_dates.str.split("|")).explode("ref")
m["ref"] = pd.to_datetime(m.ref)
for k in ["H", "LE", "R"]:
    m["ref_" + k] = z[k].reindex(m.ref).values
    m["d" + k] = m[k] - m["ref_" + k]
assert len(m) == 5746
out = {}
for name, df in [("overall", m), *list(m.groupby("window"))]:
    e = df.groupby("ref").event_id.nunique()
    b = df.groupby("ref").block.nunique()
    out[name] = {
        "nref": int(len(e)),
        "maxevents": int(e.max()),
        "multievent": int(sum(e > 1)),
        "cross": int(sum(b > 1)),
        "cross_event_counts": e[b > 1].value_counts().sort_index().to_dict(),
        "maxblocks": int(b.max()),
    }
    if name == "overall":
        continue
    vals = df.groupby(["event_id", "time_local"])[["dH", "dLE"]].mean()
    out[name]["hours"] = vals.mean().tolist()
    out[name]["events"] = vals.groupby(level=0).mean().mean().tolist()
    for kind in ["strict", "partial"]:
        v = df.dropna(subset=["R", "ref_R"]).copy()
        v = v[
            v.groupby("time_local").ref.transform("size")
            >= (v.n_controls if kind == "strict" else 3)
        ]
        t = v.groupby(["event_id", "time_local"])[["R", "ref_R", "dR", "dH", "dLE"]].mean()
        u = t[t.groupby(level=0).R.transform("size") >= 3]
        a = u.groupby(level=0).mean()
        out[name][kind] = [
            len(a),
            len(u),
            a.mean().to_dict(),
            a.dR.std(),
            a.dR.median(),
            a.R.abs().mean(),
        ]
    for k in ["H", "LE"]:
        V = np.zeros(3)
        W = (1 / df.n / df.n_controls) / df.event_id.nunique()
        for yr, g in df.assign(ww=W).groupby("year"):
            r = g["d" + k].values
            d = g.assign(score=g.ww.values * (r - np.average(r, weights=g.ww)))
            for j, by in enumerate(["block", "ref", ["block", "ref"]]):
                u = d.groupby(by).score.sum()
                V[j] += (u * u).sum() * len(u) / (len(u) - 1)
        mu = out[name]["events"][int(k == "LE")]
        out[name]["cluster_" + k] = [mu, np.sqrt(V[0]), np.sqrt(V[0] + V[1] - V[2])]
print(json.dumps(out, indent=1))
(w / "QA/independent_check.json").write_text(json.dumps(out, indent=1), encoding="utf8")
