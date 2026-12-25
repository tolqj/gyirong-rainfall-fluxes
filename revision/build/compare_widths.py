"""Tabulate both the Table S4 baseline and the recalculation with synchronized resampling."""

from pathlib import Path
import pandas as pd, numpy as np

P = Path(__file__).resolve().parents[1] / "analysis_reuse"
a = pd.read_csv(P / "ABC_mean_intervals.csv")
d = pd.read_csv(P / "Data_S1_delete_each_cross_block_reference.csv")
z = d.merge(
    a.loc[a.method.eq("A"), ["window", "target", "ci_low", "ci_high", "width"]].rename(
        columns={"ci_low": "Table_S4_low", "ci_high": "Table_S4_high", "width": "Table_S4_width"}
    ),
    how="left",
    on=["window", "target"],
    validate="many_to_one",
)
assert len(z) == 2188 and z.Table_S4_width.notna().all()
z["width_ratio_vs_Table_S4"] = z.deleted_width / z.Table_S4_width
z["width_change_percent_vs_Table_S4"] = 100 * (z.width_ratio_vs_Table_S4 - 1)
assert np.allclose(z.width_ratio_vs_full, z.deleted_width / z.full_fixed_bootstrap_width)
assert np.allclose(z.width_ratio_vs_common, z.deleted_width / z.common_original_width)
z = z[
    [
        "control_time",
        "window",
        "target",
        "global_events_E",
        "global_blocks_B",
        "window_events_E",
        "window_blocks_B",
        "window_links_removed",
        "n_events_after",
        "n_hours_after",
        "Table_S4_low",
        "Table_S4_high",
        "Table_S4_width",
        "full_fixed_bootstrap_width",
        "common_original_width",
        "deleted_width",
        "width_ratio_vs_Table_S4",
        "width_change_percent_vs_Table_S4",
        "width_ratio_vs_full",
        "width_ratio_vs_common",
    ]
]
z.to_csv(
    P / "Data_S1_widths_against_Table_S4.csv",
    index=False,
    encoding="utf-8-sig",
    float_format="%.12g",
)
print("Deletion baselines verified against Table S4, full redrawn and common redrawn widths.")
