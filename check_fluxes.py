"""Recalculate the two event-weighted mean differences from the recorded matches."""

import csv
import gzip
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent


def rows(name):
    path = ROOT / name
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def main():
    hours = {
        r["time_local"]: (float(r["H"]), float(r["LE"]))
        for r in rows("data/source_hourly_research_table.csv.gz")
        if r["H"] and r["LE"]
    }
    events = {
        r["event_id"]
        for r in rows("results/event_catalog.csv")
        if r["period"] == "main" and r["eligible"] == "True"
    }
    cases = {
        r["time_local"]: (r["event_id"], int(r["lag"]))
        for r in rows("results/event_hourly.csv")
        if r["event_id"] in events
    }
    refs = defaultdict(set)
    for link in rows("results/matched_control_links.csv"):
        t = link["case_time"]
        if t in cases and link["qc"] == "3":
            refs[t].add(link["control_time"])
    counts = (
        len(events),
        len(cases),
        len(refs),
        sum(map(len, refs.values())),
        len(set().union(*refs.values())),
    )
    if counts != (48, 1552, 1160, 5746, 1154):
        raise ValueError(f"Unexpected event and reference counts: {counts}")

    means = {
        (r["window"], r["variable"]): r
        for r in rows("results/effect_summary.csv")
        if r["period"] == "main"
    }
    print("Window (h)  Events   Hours     H        LE   (W m^-2)")
    for label, start, end in [("early", 1, 24), ("delayed", 25, 72)]:
        by_event = defaultdict(list)
        for t, dry in sorted(refs.items()):
            event, lag = cases[t]
            if not start <= lag <= end:
                continue
            if not 3 <= len(dry) <= 5:
                raise ValueError(f"Invalid reference count at {t}")
            delta = tuple(hours[t][j] - fmean(hours[d][j] for d in dry) for j in (0, 1))
            by_event[event].append(delta)
        groups = [group for group in by_event.values() if len(group) >= 3]
        values = []
        for j, flux in enumerate(("H", "LE")):
            value = fmean(fmean(pair[j] for pair in group) for group in groups)
            saved = means[label, "anomaly_" + flux]
            if len(groups) != int(saved["n_events"]) or not isclose(
                value, float(saved["mean"]), abs_tol=1e-6
            ):
                raise ValueError(f"Mismatch for {label} {flux}")
            values.append(value)
        window = f"{start}-{end}"
        print(
            f"{window:10} {len(groups):7} {sum(map(len, groups)):7} {values[0]:+8.2f} {values[1]:+8.2f}"
        )


if __name__ == "__main__":
    main()
