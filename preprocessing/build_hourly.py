"""Align the 24 TPDC tables on local time and check each field against the hourly input."""

from pathlib import Path
import csv
import hashlib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFERENCE = ROOT / "data" / "source_hourly_research_table.csv.gz"


def clean(work):
    groups = {g: [] for g in ["FLUX", "MET", "RADM", "SOIL"]}
    qa_rows = []
    with (HERE / "source_files.csv").open(encoding="utf-8-sig", newline="") as handle:
        files = list(csv.DictReader(handle))
    assert len(files) == len({r["source_file"] for r in files}) == 24
    for info in sorted(files, key=lambda r: r["source_file"]):
        member = HERE / "raw" / info["source_file"]
        group, year_text = info["group"], info["year"]
        assert (
            hashlib.sha256(member.read_bytes()).hexdigest() == info["sha256_computed_locally"]
        ), member
        frame = pd.read_csv(member)
        raw_rows = len(frame)
        frame = frame.drop(
            columns=[column for column in frame if column.startswith("Unnamed:")], errors="ignore"
        )
        frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce")
        data_columns = [
            column
            for column in frame.columns
            if column != "Timestamp"
            and not column.upper().startswith("QC_")
            and not column.upper().endswith("_QC")
        ]
        sentinel_replaced = 0
        for column in data_columns:
            numeric = pd.to_numeric(frame[column], errors="coerce")
            sentinel = numeric.abs() >= 9000
            sentinel_replaced += int(sentinel.sum())
            frame[column] = numeric.mask(sentinel)
        valid_by_row = frame[data_columns].notna().any(axis=1)
        if valid_by_row.any():
            last_index = valid_by_row[valid_by_row].index[-1]
            frame = frame.loc[:last_index].copy()
        else:
            frame = frame.iloc[0:0].copy()
        frame.insert(1, "year", int(year_text))
        frame.insert(2, "dataset_type", group)
        frame.insert(3, "source_file", Path(member).name)
        groups[group].append(frame)
        measure_cells = max(1, len(frame) * len(data_columns))
        missing_cells = int(frame[data_columns].isna().sum().sum())
        qa_rows.append(
            {
                "dataset_type": group,
                "year": int(year_text),
                "source_file": Path(member).name,
                "raw_rows": raw_rows,
                "optimized_rows": len(frame),
                "trimmed_rows": raw_rows - len(frame),
                "sentinel_cells_replaced": sentinel_replaced,
                "measurement_missing_percent": round(missing_cells / measure_cells * 100, 3),
                "first_timestamp": frame["Timestamp"].min().isoformat() if len(frame) else "",
                "last_timestamp": frame["Timestamp"].max().isoformat() if len(frame) else "",
            }
        )
    for group, frames in groups.items():
        combined = pd.concat(frames, ignore_index=True).sort_values("Timestamp")
        combined.to_csv(
            work / f"jilong_{group.lower()}_hourly_clean.csv.gz",
            index=False,
            encoding="utf-8-sig",
            compression="gzip",
        )
    pd.DataFrame(qa_rows).to_csv(work / "cleaning_audit.csv", index=False)


MET = ["Ta_2m", "RH_2m", "WS_10m", "Precip", "Pressure"]
RAD = ["Rsd", "Rsu", "Rld", "Rlu"]
SOIL = ["soilT_0.1m", "soilT_0.2m", "VWC_0.1m", "G_0.1m"]


def align(work):
    groups = {}
    for group in ["flux", "met", "radm", "soil"]:
        path = work / f"jilong_{group}_hourly_clean.csv.gz"
        df = pd.read_csv(path, parse_dates=["Timestamp"]).set_index("Timestamp")
        assert not df.index.has_duplicates
        groups[group] = df
    index = pd.date_range("2021-01-01 00:00", "2026-08-27 08:00", freq="h")
    table = pd.DataFrame(index=index)
    table.index.name = "time_local"
    table["time_utc"] = index.tz_localize("Asia/Shanghai").tz_convert("UTC").astype(str)
    for group, cols in [("met", MET), ("radm", RAD), ("soil", SOIL)]:
        df = groups[group].reindex(index)
        for col in cols:
            qc = next((c for c in df.columns if c.lower() == ("qc_" + col).lower()), None)
            s = df[col].astype(float)
            keep = np.isfinite(s)
            if qc:
                keep &= df[qc].eq(0)
                table["qc_" + col] = df[qc]
            table[col] = s.where(keep)

    flux = groups["flux"].reindex(index)
    rad_good = table[RAD].notna().all(axis=1)
    soil_heat_good = table["G_0.1m"].notna()
    for col in ["NETRAD", "G", "SG"]:
        values = flux[col].astype(float)
        table[col] = values.where(np.isfinite(values))
    # Use co-processed FLUX NETRAD/G; G is surface heat flux per the matched
    # manufacturer dictionary and already includes SG. Do not add SG twice.
    aux_good = rad_good & soil_heat_good & table[["NETRAD", "G"]].notna().all(axis=1)
    table["A"] = (table.NETRAD - table.G).where(aux_good)
    for target in ["H", "LE"]:
        table["raw_" + target] = flux[target]
        table[target + "_QC"] = flux[target + "_QC"]
        finite = np.isfinite(flux[target])
        table[target] = flux[target].where(finite & flux[target + "_QC"].isin([1, 2, 3]))
        table[target + "_q6"] = flux[target].where(
            finite & flux[target + "_QC"].isin([1, 2, 3, 4, 5, 6])
        )
    table["D"] = table.A - table.H - table.LE
    table["D_q6"] = table.A - table.H_q6 - table.LE_q6
    table["year"] = table.index.year
    # BJT calendar features; these are not solar-time coordinates.
    hour = table.index.hour.to_numpy() + table.index.minute.to_numpy() / 60
    doy = table.index.dayofyear.to_numpy()
    table["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    table["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    table["doy_sin"] = np.sin(2 * np.pi * (doy - 1) / 365.25)
    table["doy_cos"] = np.cos(2 * np.pi * (doy - 1) / 365.25)
    return table


def main():
    work = HERE / "rebuilt"
    work.mkdir(exist_ok=True)
    clean(work)
    table = align(work)
    path = work / "source_hourly_research_table.csv"
    table.to_csv(path)
    rebuilt = pd.read_csv(path)
    frozen = pd.read_csv(REFERENCE)
    assert len(rebuilt) == len(frozen) == 49545
    assert rebuilt.time_local.is_unique
    # Compare after re-reading both serialized tables to avoid gzip header and newline effects.
    pd.testing.assert_frame_equal(rebuilt, frozen, check_exact=True)
    print(
        f"24 TPDC files verified. All {len(rebuilt)} hourly rows and {len(rebuilt.columns)} fields agree exactly after parsing."
    )


if __name__ == "__main__":
    main()
