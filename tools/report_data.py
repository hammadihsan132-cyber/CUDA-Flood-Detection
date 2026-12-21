"""Collects every number used by the report / slides from the raw result files.

Nothing is typed in by hand: legacy numbers come from results/legacy/*.csv, new numbers from
results/benchmark_results.csv (only if it exists and is not from the host emulation), test status
from the stored ctest logs. Missing data is reported as missing, never invented.
"""
import glob, json, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"

def md_table(df, fmt=None):
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join((fmt.get(c, "{}")).format(r[c]) if pd.notna(r[c]) else "-" for c in cols) + " |")
    return "\n".join(out)

def load():
    D = {"warnings": []}
    # ---------------- legacy ----------------
    b = pd.read_csv(R / "legacy" / "batch_25_final_summary.csv")
    s = pd.read_csv(R / "legacy" / "performance.csv")
    b["mp"] = b.width * b.height / 1e6
    D["legacy_n"] = len(b)
    D["legacy_kernel_share"] = (100 * b.kernel_ms / b.gpu_end_to_end_ms).mean()
    D["legacy_transfer_share"] = (100 * (b.h2d_ms + b.d2h_ms) / b.gpu_end_to_end_ms).mean()
    D["legacy_d2h_share"] = (100 * b.d2h_ms / b.gpu_end_to_end_ms).mean()
    D["legacy_kernel_ms"] = b.kernel_ms.mean(); D["legacy_e2e_ms"] = b.gpu_end_to_end_ms.mean()
    D["legacy_cpu_ms_min"] = b.cpu_ms.min(); D["legacy_cpu_ms_max"] = b.cpu_ms.max()
    D["legacy_cpu_spread"] = b.cpu_ms.max() / b.cpu_ms.min()
    D["legacy_speedup_min"] = b.speedup.min(); D["legacy_speedup_max"] = b.speedup.max(); D["legacy_speedup_mean"] = b.speedup.mean()
    D["legacy_kernel_cv"] = 100 * b.kernel_ms.std() / b.kernel_ms.mean()
    D["legacy_d2h_min"] = b.d2h_ms.min(); D["legacy_d2h_max"] = b.d2h_ms.max()
    b["h2d_gbs"] = (b.mp * 3 / 1e3) / (b.h2d_ms / 1e3)          # MB -> GB
    b["d2h_gbs"] = (b.mp * 4 / 1e3) / (b.d2h_ms / 1e3)          # mask N + highlight 3N
    b["eff_kernel_gbs"] = (b.mp * 1e6 * 19 / 1e9) / (b.kernel_ms / 1e3)
    b["max_e2e_speedup_if_kernel_free"] = b.cpu_ms / (b.h2d_ms + b.d2h_ms)
    D["legacy_h2d_gbs"] = (b.h2d_gbs.min(), b.h2d_gbs.max()); D["legacy_d2h_gbs"] = (b.d2h_gbs.min(), b.d2h_gbs.max())
    D["legacy_eff_kernel_gbs"] = (b.eff_kernel_gbs.min(), b.eff_kernel_gbs.max())
    D["legacy_amdahl"] = (b.max_e2e_speedup_if_kernel_free.min(), b.max_e2e_speedup_if_kernel_free.max())
    D["legacy_agree_all"] = bool((b.mask_agreement_percent == 100).all() and (s.mask_agreement_percent == 100).all())
    D["legacy_images"] = len(b) + len(s)
    summ = b.groupby(["width", "height"]).agg(images=("image", "count"), cpu_ms=("cpu_ms", "mean"), h2d_ms=("h2d_ms", "mean"),
            kernel_ms=("kernel_ms", "mean"), d2h_ms=("d2h_ms", "mean"), e2e_ms=("gpu_end_to_end_ms", "mean"),
            speedup_min=("speedup", "min"), speedup_max=("speedup", "max")).reset_index()
    sr = s.rename(columns={"gpu_end_to_end_ms": "e2e_ms"})[["width", "height", "cpu_ms", "h2d_ms", "kernel_ms", "d2h_ms", "e2e_ms", "speedup"]].copy()
    sr["images"] = 1; sr["speedup_min"] = sr.speedup; sr["speedup_max"] = sr.speedup
    allr = pd.concat([sr.drop(columns="speedup"), summ]).sort_values("width").reset_index(drop=True)
    D["legacy_table"] = md_table(allr[["width", "height", "images", "cpu_ms", "h2d_ms", "kernel_ms", "d2h_ms", "e2e_ms", "speedup_min", "speedup_max"]],
        {"width": "{:.0f}", "height": "{:.0f}", "images": "{:.0f}", "cpu_ms": "{:.1f}", "h2d_ms": "{:.2f}", "kernel_ms": "{:.2f}", "d2h_ms": "{:.2f}", "e2e_ms": "{:.2f}", "speedup_min": "{:.1f}", "speedup_max": "{:.1f}"}).replace("width | height | images | cpu_ms | h2d_ms | kernel_ms | d2h_ms | e2e_ms | speedup_min | speedup_max", "W | H | images | CPU ms | H2D ms | kernel ms | D2H ms | GPU e2e ms | speedup min | speedup max")
    # ---------------- colour-rule accuracy (legacy analysis files) ----------------
    w = pd.read_csv(R / "legacy" / "water_color_analysis.csv")
    D["rule_images"] = len(w); D["rule_recall_mean"] = w.Current_Threshold_Water_Recall_Percent.mean()
    D["rule_recall_min"] = w.Current_Threshold_Water_Recall_Percent.min(); D["rule_recall_max"] = w.Current_Threshold_Water_Recall_Percent.max()
    good = w[w.Candidate_Precision_Percent > 0]
    D["rule_prec_min"] = good.Candidate_Precision_Percent.min(); D["rule_prec_max"] = good.Candidate_Precision_Percent.max(); D["rule_prec_n"] = len(good)
    D["rule_zero_hit_images"] = int((w.Current_Threshold_Water_Hits == 0).sum())
    # ---------------- U-Net ----------------
    up = R / "unet_audit.json"
    D["unet"] = json.loads(up.read_text()) if up.exists() else None
    # ---------------- system / new benchmark ----------------
    sp = R / "system_info.json"; D["sysinfo"] = json.loads(sp.read_text()) if sp.exists() else None
    bp = R / "benchmark_results.csv"; D["bench"] = None
    if bp.exists():
        df = pd.read_csv(bp)
        if df.empty: D["warnings"].append("benchmark_results.csv is empty")
        elif df.gpu_emulated.max() == 1: D["warnings"].append("benchmark_results.csv comes from the host emulation and was ignored")
        else:
            df["block"] = df.block_x.astype(str) + "x" + df.block_y.astype(str); D["bench"] = df
    # ---------------- test status ----------------
    D["tests"] = {"cpu_unit": None, "emulated": None, "gpu": None, "logs": []}
    for f in sorted(glob.glob(str(R / "test_logs" / "*.txt"))):
        t = Path(f).read_text(errors="ignore"); name = Path(f).name; D["tests"]["logs"].append(name)
        def passed(test): return re.search(rf"Test\s+#\d+: {test}\s+\.+\s+Passed", t) is not None
        if passed("cpu_unit_tests"): D["tests"]["cpu_unit"] = name
        if passed("emulated_gpu_logic_tests"): D["tests"]["emulated"] = name
        if passed("gpu_tests"): D["tests"]["gpu"] = name
    return D

def bench_tables(D):
    """Markdown tables + computed findings from the new benchmark, or None."""
    df = D["bench"]
    if df is None: return None
    ref = df[(df.block == "16x16") & (df.morph == "global") & (df.pinned == 0)].sort_values("megapixels")
    T = {}
    t = ref[["width", "height", "megapixels", "cpu1_ms_median", "cpuN_threads", "cpuN_ms_median", "h2d_ms_median", "kernel_ms_median", "d2h_ms_median", "total_ms_median",
             "speedup_kernel_vs_cpu1", "speedup_e2e_vs_cpu1", "gpu_e2e_mpix_s", "cpu1_mpix_s"]].copy()
    t.columns = ["W", "H", "MPix", "CPU 1T ms", "CPU threads", "CPU NT ms", "H2D ms", "kernel ms", "D2H ms", "GPU e2e ms", "speedup kernel", "speedup e2e", "GPU MPix/s", "CPU MPix/s"]
    T["resolution"] = md_table(t, {"MPix": "{:.2f}", "CPU 1T ms": "{:.2f}", "CPU NT ms": "{:.2f}", "H2D ms": "{:.3f}", "kernel ms": "{:.3f}", "D2H ms": "{:.3f}", "GPU e2e ms": "{:.3f}",
                                    "speedup kernel": "{:.1f}", "speedup e2e": "{:.1f}", "GPU MPix/s": "{:.0f}", "CPU MPix/s": "{:.1f}", "CPU threads": "{:.0f}"})
    big = ref.iloc[-1]; small = ref.iloc[0]
    T["largest"] = big; T["smallest"] = small
    be = ref[ref.speedup_e2e_vs_cpu1 >= 1.0]
    T["breakeven"] = None if be.empty else int(be.iloc[0].width)
    # block comparison at the largest width
    wmax = df.width.max()
    blk = df[(df.width == wmax) & (df.morph == "global") & (df.pinned == 0)][["block", "threads_per_block", "grid_x", "grid_y", "kernel_ms_median", "kernel_ms_stddev", "total_ms_median", "occupancy_threshold", "occupancy_morph"]].copy()
    blk.columns = ["block", "threads", "grid x", "grid y", "kernel ms (median)", "kernel ms (sd)", "e2e ms (median)", "occupancy threshold", "occupancy morph"]
    T["blocks"] = md_table(blk, {"kernel ms (median)": "{:.3f}", "kernel ms (sd)": "{:.3f}", "e2e ms (median)": "{:.3f}", "occupancy threshold": "{:.2f}", "occupancy morph": "{:.2f}"})
    if len(blk) > 1:
        best = blk.loc[blk["kernel ms (median)"].idxmin()]; worst = blk.loc[blk["kernel ms (median)"].idxmax()]
        T["block_best"] = (best.block, best["kernel ms (median)"], worst.block, worst["kernel ms (median)"], 100 * (worst["kernel ms (median)"] / best["kernel ms (median)"] - 1))
    # morph
    mo = df[(df.width == wmax) & (df.block == "16x16") & (df.pinned == 0)][["morph", "morph_ms_median", "kernel_ms_median", "total_ms_median"]].copy()
    mo.columns = ["morphology kernel", "4 morphology kernels ms", "all kernels ms", "e2e ms"]
    T["morph"] = md_table(mo, {"4 morphology kernels ms": "{:.3f}", "all kernels ms": "{:.3f}", "e2e ms": "{:.3f}"}) if len(mo) > 1 else None
    if len(mo) > 1:
        g = mo[mo["morphology kernel"] == "global"].iloc[0]; sh = mo[mo["morphology kernel"] == "shared"].iloc[0]
        T["morph_ratio"] = g["4 morphology kernels ms"] / sh["4 morphology kernels ms"]
    pn = df[(df.width == wmax) & (df.block == "16x16") & (df.morph == "global")][["pinned", "h2d_ms_median", "d2h_ms_median", "stage_ms_median", "total_ms_median"]].copy()
    pn["pinned"] = pn.pinned.map({0: "pageable", 1: "pinned staging"})
    pn.columns = ["host memory", "H2D ms", "D2H ms", "host staging memcpy ms", "e2e ms"]
    T["pinned"] = md_table(pn, {"H2D ms": "{:.3f}", "D2H ms": "{:.3f}", "host staging memcpy ms": "{:.3f}", "e2e ms": "{:.3f}"}) if len(pn) > 1 else None
    T["kernel_fraction_big"] = 100 * big.kernel_fraction; T["transfer_fraction_big"] = 100 * big.transfer_fraction
    T["mismatch_total"] = int(df.mask_mismatch_pixels.sum() + df.highlight_byte_mismatches.sum()); T["configs"] = len(df)
    return T
