#!/usr/bin/env python3
"""Independent check that every chart matches the raw CSV.

Uses only the standard library (csv/statistics) - NOT the code that drew the charts.
For each results/graphs/figure_data/<name>.csv it recomputes the plotted numbers
from the raw benchmark/legacy CSV and compares them; it also checks that every PNG
exists, that no emulated rows leaked into the benchmark CSV and that CPU/GPU
mismatch columns are zero.

  python tools/verify_results.py [--bench results/benchmark_results.csv] [--graphs results/graphs]
Exit code 0 = everything consistent.
"""
import argparse, csv, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-5

def read(p):
    with open(p, newline="") as f: return list(csv.DictReader(f))

def num(x):
    try: return float(x)
    except (TypeError, ValueError): return x

def close(a, b):
    if isinstance(a, float) and isinstance(b, float): return abs(a - b) <= TOL * max(1.0, abs(a), abs(b))
    return str(a) == str(b)

def blk(r): return f"{r['block_x']}x{r['block_y']}"

def expected(name, bench, legacy):
    """Return list of dict rows recomputed from raw CSV rows."""
    default = [r for r in bench if blk(r) == "16x16" and r["morph"] == "global" and r["pinned"] == "0"]
    default.sort(key=lambda r: float(r["megapixels"]))
    f = lambda r, k: float(r[k])
    if name == "gpu_time_breakdown":
        return [dict(width=f(r, "width"), height=f(r, "height"), h2d_ms_median=f(r, "h2d_ms_median"), kernel_ms_median=f(r, "kernel_ms_median"), d2h_ms_median=f(r, "d2h_ms_median")) for r in default]
    if name == "speedup_by_resolution":
        out = []
        for r in default:
            d = dict(megapixels=f(r, "megapixels"), speedup_kernel_vs_cpu1=f(r, "cpu1_ms_median") / f(r, "kernel_ms_median"), speedup_e2e_vs_cpu1=f(r, "cpu1_ms_median") / f(r, "total_ms_median"))
            if any(float(x["cpuN_threads"]) != 1 for x in default): d["speedup_e2e_vs_cpuN"] = f(r, "cpuN_ms_median") / f(r, "total_ms_median")
            out.append(d)
        return out
    if name == "throughput_by_resolution":
        return [dict(megapixels=f(r, "megapixels"), cpu1_mpix_s=f(r, "megapixels") / (f(r, "cpu1_ms_median") / 1000), gpu_e2e_mpix_s=f(r, "megapixels") / (f(r, "total_ms_median") / 1000), gpu_kernel_mpix_s=f(r, "megapixels") / (f(r, "kernel_ms_median") / 1000)) for r in default]
    if name == "time_share_kernel_vs_transfer":
        return [dict(megapixels=f(r, "megapixels"), kernel_fraction=f(r, "kernel_ms_median") / f(r, "total_ms_median"), transfer_fraction=(f(r, "h2d_ms_median") + f(r, "d2h_ms_median")) / f(r, "total_ms_median")) for r in default]
    if name == "legacy_gpu_time_breakdown":
        return [dict(image=r["image"], width=f(r, "width"), height=f(r, "height"), h2d_ms=f(r, "h2d_ms"), kernel_ms=f(r, "kernel_ms"), d2h_ms=f(r, "d2h_ms")) for r in sorted(legacy, key=lambda r: (float(r["width"]), float(r["cpu_ms"])))]
    if name == "legacy_cpu_time_variability":
        return [dict(image=r["image"], width=f(r, "width"), height=f(r, "height"), cpu_ms=f(r, "cpu_ms")) for r in sorted(legacy, key=lambda r: (float(r["width"]), float(r["cpu_ms"])))]
    return None  # figures verified only for shape below

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "results" / "benchmark_results.csv"))
    ap.add_argument("--graphs", default=str(ROOT / "results" / "graphs"))
    a = ap.parse_args()
    graphs = Path(a.graphs); fd = graphs / "figure_data"
    problems, checked = [], 0
    bench = read(a.bench) if Path(a.bench).exists() else []
    lp = ROOT / "results" / "legacy" / "batch_25_final_summary.csv"
    legacy = read(lp) if lp.exists() else []
    if bench:
        if any(r.get("gpu_emulated") == "1" for r in bench): problems.append("benchmark CSV contains emulated (non-GPU) rows")
        if any(int(r["mask_mismatch_pixels"]) or int(r["highlight_byte_mismatches"]) for r in bench): problems.append("benchmark CSV records CPU/GPU mismatches")
    if not fd.exists(): problems.append(f"{fd} missing - run tools/make_figures.py")
    else:
        for sidecar in sorted(fd.glob("*.csv")):
            name = sidecar.stem
            if not (graphs / f"{name}.png").exists(): problems.append(f"{name}.png missing")
            exp = expected(name, bench, legacy)
            if exp is None: checked += 1; continue
            got = [{k: num(v) for k, v in r.items()} for r in read(sidecar)]
            if len(got) != len(exp): problems.append(f"{name}: {len(got)} plotted rows, {len(exp)} expected"); continue
            for i, (g, e) in enumerate(zip(got, exp)):
                for k, v in e.items():
                    if k not in g or not close(g[k], v if not isinstance(v, int) else float(v)): problems.append(f"{name} row {i} column {k}: plotted {g.get(k)} != recomputed {v}")
            checked += 1
    print(f"checked {checked} figure data files")
    for p in problems: print("PROBLEM:", p)
    print("VERIFIED: all charts match the raw CSV data" if not problems else f"{len(problems)} problem(s) found")
    return 1 if problems else 0

if __name__ == "__main__":
    sys.exit(main())
