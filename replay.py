"""Recalculate the Gyirong flux contrasts in a fresh working directory."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JOBS = (
    "analysis/analyze_paper6.py",
    "analysis/analyze_independent_check.py",
    "revision/analysis_energy/analyze_revision.py",
    "revision/analysis_energy/audit_revision.py",
    "revision/analysis_reuse/compute_reuse.py",
    "revision/analysis_reuse/verify_reuse.py",
    "revision/build/verify_statistics.py",
    "revision/build/compare_widths.py",
    "review4/analyze_review4.py",
)
PLOTS = ("revision/build/supplots.py", "review4/plot_s3.py")
CHECKS = (
    "results/independent_validation.json",
    "revision/analysis_energy/validation.json",
    "revision/analysis_energy/independent_audit.json",
    "revision/analysis_reuse/independent_verification.json",
)


def inventory():
    lines = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
    files = []
    for line in lines:
        expected, name = line.split("  ", 1)
        file = ROOT / name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Missing or changed file: {name}")
        files.append(name)
    print(f"Verified {len(files)} archived files.", flush=True)
    return files


def calculate(job, work):
    print(f"Running {job}", flush=True)
    subprocess.run([sys.executable, "-X", "utf8", str(work / job)], cwd=work, check=True)


def compare(work, tables):
    import pandas as pd

    if len(tables) != 60:
        raise SystemExit(f"Expected 60 result tables, found {len(tables)}.")
    same, line_endings, numeric = 0, 0, []
    for name in tables:
        original, new = ROOT / name, work / name
        a, b = original.read_bytes(), new.read_bytes()
        if a == b:
            same += 1
        elif a.replace(b"\r\n", b"\n") == b.replace(b"\r\n", b"\n"):
            line_endings += 1
        else:
            pd.testing.assert_frame_equal(
                pd.read_csv(original), pd.read_csv(new), atol=1e-9, rtol=1e-8, obj=name
            )
            numeric.append(name)
    print(
        f"60 tables checked: {same} byte-identical, {line_endings} differ only in newlines, "
        f"{len(numeric)} agree within numerical tolerance."
    )
    for name in numeric:
        print(f"Numerical match: {name}")
    for name in CHECKS:
        check = json.loads((work / name).read_text(encoding="utf8"))
        if not check["all_pass"]:
            raise SystemExit(f"Check failed: {name}")
        print(f"{name}: {len(check['checks'])} checks passed")
    df = pd.read_csv(work / "results/effect_summary.csv")
    for window in ("early", "delayed"):
        rows = df.loc[(df.period == "main") & (df.window == window)].set_index("variable")
        for v in ("H", "LE"):
            row = rows.loc["anomaly_" + v]
            print(
                f"{window:7}  {v:2}  n={int(row.n_events)}  {row['mean']:+.2f} "
                f"[{row.ci_low:+.2f}, {row.ci_high:+.2f}] W m^-2"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check the download without installing packages",
    )
    parser.add_argument(
        "--from-raw",
        action="store_true",
        help="First rebuild the hourly grid from 24 source tables",
    )
    parser.add_argument("--no-figures", action="store_true", help="Skip Figures S1 to S3")
    args = parser.parse_args()
    files = inventory()
    if args.verify_only:
        return
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise SystemExit("Unset PYTHONOPTIMIZE and run without -O to enable all checks.")
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=runs))
    print(f"Working directory: {work}", flush=True)
    (work / "revision/QA").mkdir(parents=True)
    # Never seed a run with derived outputs.
    inputs = [
        "data/source_hourly_research_table.csv.gz",
        "protocol/protocol_frozen.json",
        "revision/analysis_energy/revision_protocol.json",
        *JOBS,
    ]
    if args.from_raw:
        inputs.extend(name for name in files if name.startswith("preprocessing/"))
    if not args.no_figures:
        inputs.extend(PLOTS)
    for name in inputs:
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    if args.from_raw:
        calculate("preprocessing/build_hourly.py", work)
    for job in JOBS:
        calculate(job, work)
    # The gzip header carries a creation time. Compare the decompressed table.
    hourly = "data/analysis_hourly.csv.gz"
    a = gzip.decompress((ROOT / hourly).read_bytes())
    b = gzip.decompress((work / hourly).read_bytes())
    if a.replace(b"\r\n", b"\n") != b.replace(b"\r\n", b"\n"):
        import pandas as pd

        pd.testing.assert_frame_equal(
            pd.read_csv(ROOT / hourly),
            pd.read_csv(work / hourly),
            atol=1e-9,
            rtol=1e-8,
            obj=hourly,
        )
    if not args.no_figures:
        for job in PLOTS:
            calculate(job, work)
    tables = [
        name
        for name in files
        if name.endswith(".csv")
        and name.startswith(("results/", "revision/", "review4/"))
        and name != "review4/local_terrain.csv"
    ]
    compare(work, tables)


if __name__ == "__main__":
    main()
