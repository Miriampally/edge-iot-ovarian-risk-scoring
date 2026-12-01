#!/usr/bin/env python3
"""
Extension of edge_experiments.py (imported unchanged) that answers reviewer comments:

  X1  mixed-size workload: study sizes resampled from the 143-folder manifest; edge time interpolated
      from the four measured points; cloud uploads the folder (or a fraction f of it = selected-series
      baseline, parametric until real per-series sizes are measured)
  X2  load with mixed sizes and k edge workers (k = 1, 2, 4), Poisson arrivals, FIFO
  X3  sensitivity to the inference-time CV, to the cloud inference time and to the outage probability
      near the 5% boundary (cloud p95)
  X4  robustness to the random seed: the headline run repeated for 20 independent master seeds

Everything here is SIMULATED. The only measured inputs are the four edge pipeline times, RTT, uplink
speed (21.2 Mbps, non-clinical network) and the study sizes. The edge time of an arbitrary study is
interpolated (log-log) from the four measured points: an assumption that real per-study timings
(cold/warm benchmark) should replace.

Usage:  python edge_experiments_ext.py --manifest study_manifest.csv --out results_ext
"""
from __future__ import annotations
import argparse, csv, heapq
from dataclasses import replace
from pathlib import Path
import numpy as np
import edge_experiments as ee

MEAS_MB = np.array([30.0, 111.8, 515.0, 1610.0])   # sizes of the four timed patients (nominal)
MEAS_S = np.array([3.4, 6.5, 11.2, 50.1])         # measured mean edge pipeline times (s)


EDGE = {"a": None, "b": None, "sig": None}     # set by load_timings(); None = legacy 4-point interpolation
COLD = {"a": None, "b": None, "sig": None}


def load_timings(path):
    """Fit log(time) = a + b log(MB) to the per-study warm mean (and the cold call) of a benchmark CSV
    (columns study,size_mb,mode,run,seconds,import_s). Residual SD of log time gives the between-study spread;
    the mean within-study CV of the warm runs is added in quadrature."""
    from collections import defaultdict
    w, c, mb = defaultdict(list), {}, {}
    with open(path) as f:
        for r in csv.DictReader(f):
            mb[r["study"]] = float(r["size_mb"])
            if r["mode"] == "warm":
                w[r["study"]].append(float(r["seconds"]))
            else:
                c[r["study"]] = float(r["seconds"])
    st = sorted(w, key=lambda k: mb[k])
    x = np.log([mb[k] for k in st]); y = np.log([np.mean(w[k]) for k in st]); yc = np.log([c[k] for k in st])
    cvw = float(np.mean([np.std(w[k], ddof=1) / np.mean(w[k]) for k in st]))
    b, a = np.polyfit(x, y, 1); bc, ac = np.polyfit(x, yc, 1)
    sres = float(np.std(y - (a + b * x), ddof=2)); sresc = float(np.std(yc - (ac + bc * x), ddof=2))
    EDGE.update(a=float(a), b=float(b), sig=float(np.hypot(sres, cvw)), res=sres, cvw=cvw, n=len(st),
                means=np.array([np.mean(w[k]) for k in st]), mb=np.array([mb[k] for k in st]))
    COLD.update(a=float(ac), b=float(bc), sig=sresc, med=float(np.median(np.exp(yc))))
    return st


def edge_time(mb):
    """Edge pipeline time (s) for a study folder of mb MB; clamped (flat) outside 30-1610 MB."""
    if EDGE["a"] is not None:
        return np.exp(EDGE["a"] + EDGE["b"] * np.log(np.clip(mb, 30.0, 1610.0)))
    return np.exp(np.interp(np.log(np.clip(mb, MEAS_MB[0], MEAS_MB[-1])),
                            np.log(MEAS_MB), np.log(MEAS_S)))


def cold_time(mb):
    return np.exp(COLD["a"] + COLD["b"] * np.log(np.clip(mb, 30.0, 1610.0)))


def edge_draw(em, p, rng):
    """Per-visit edge inference time around the expected value em."""
    if EDGE["sig"] is not None:
        return em * np.exp(rng.normal(0.0, EDGE["sig"], np.shape(em)))
    return np.maximum(0.01, rng.normal(em, em * p.cv))


def read_manifest(path):
    with open(path) as f:
        return np.array([float(r["size_mb"]) for r in csv.DictReader(f)])


def be(p, rng):
    v = ee.breakeven_bw(p, rng)
    return '>2000' if not np.isfinite(v) else round(v)


def pct(a, q):
    return float(np.percentile(a, q))


def mean_ci(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


# ---------------------------------------------------------------- X1 mixed-size latency
def mixed_times(p, sizes, n, rng, frac=1.0):
    mb = rng.choice(sizes, n, replace=True)
    lan = (mb * 8 / p.lan_mbps + 0.001) * rng.uniform(0.9, 1.4, n)
    em = edge_time(mb)
    inf_e = edge_draw(em, p, rng)
    inf_c = np.maximum(0.01, rng.normal(p.cloud_infer_s, p.cloud_infer_s * p.cv, n))
    wan = (frac * mb * 8 / p.wan_mbps + p.rtt_ms / 1000) * rng.uniform(0.9, 1.4, n)
    wait = np.where(rng.random(n) < p.outage_prob, rng.uniform(*p.outage_s, n), 0.0)
    ret = p.rtt_ms / 1000 * rng.uniform(0.9, 1.4, n)
    return p.overhead_s + lan + inf_e, p.overhead_s + lan + wan + wait + inf_c + ret


def x1(p, sizes, rng, n, reps):
    rows = []
    for frac in (1.0, 0.5, 0.25, 0.1):
        acc = {k: [] for k in ("e50", "e95", "c50", "c95", "em", "cm")}
        for _ in range(reps):
            e, c = mixed_times(p, sizes, n, rng, frac)
            acc["e50"].append(np.median(e)); acc["e95"].append(pct(e, 95))
            acc["c50"].append(np.median(c)); acc["c95"].append(pct(c, 95))
            acc["em"].append(e.mean()); acc["cm"].append(c.mean())
        rows.append({"upload_fraction": frac, **{f"{k}_{t}": round(x, 2)
                     for k, v in acc.items() for t, x in zip(("mean", "ci"), mean_ci(v))}})
    return rows


# ---------------------------------------------------------------- X2 mixed-size load, k workers
def queue_mixed(p, sizes, lam, n, k, rng):
    arr = np.cumsum(rng.exponential(3600 / lam, n))
    mb = rng.choice(sizes, n, replace=True)
    lan = (mb * 8 / p.lan_mbps + 0.001) * rng.uniform(0.9, 1.4, n)
    em = edge_time(mb)
    inf_e = edge_draw(em, p, rng)
    inf_c = np.maximum(0.01, rng.normal(p.cloud_infer_s, p.cloud_infer_s * p.cv, n))
    up = (mb * 8 / p.wan_mbps) * rng.uniform(0.9, 1.4, n)
    ret = p.rtt_ms / 1000 * rng.uniform(0.9, 1.4, n)
    free = [0.0] * k; heapq.heapify(free)
    edge = np.empty(n); cloud = np.empty(n); up_free = 0.0
    for i, a in enumerate(arr):
        s = heapq.heappop(free); end = max(a, s) + inf_e[i]; heapq.heappush(free, end)
        edge[i] = p.overhead_s + lan[i] + (end - a)
        st = max(a, up_free); up_free = st + up[i]
        cloud[i] = p.overhead_s + lan[i] + (up_free - a) + p.rtt_ms / 1000 + inf_c[i] + ret[i]
    w = n // 10
    return edge[w:], cloud[w:]


def x2(p, sizes, rng, n, reps):
    rows = []
    for lam in (10, 30, 50, 100, 300, 400, 500, 800):
        r = {"arrivals_per_hour": lam}
        for k in (1, 2, 4):
            e50, e95 = [], []
            for _ in range(reps):
                e, _c = queue_mixed(p, sizes, lam, n, k, rng)
                e50.append(np.median(e)); e95.append(pct(e, 95))
            r[f"edge_k{k}_p50"] = round(float(np.mean(e50)), 1); r[f"edge_k{k}_p95"] = round(float(np.mean(e95)), 1)
        c50, c95 = [], []
        for _ in range(reps):
            _e, c = queue_mixed(p, sizes, lam, n, 1, rng)
            c50.append(np.median(c)); c95.append(pct(c, 95))
        r["cloud_p50"] = round(float(np.mean(c50)), 1); r["cloud_p95"] = round(float(np.mean(c95)), 1)
        rows.append(r)
    return rows


# ---------------------------------------------------------------- X3 sensitivity
def x3(p, rng, n, reps):
    cv_rows, cl_rows, out_rows = [], [], []
    for cv in (0.05, 0.15, 0.30, 0.50):
        s = ee.mc_stats(replace(p, cv=cv), rng, n, reps)
        cv_rows.append({"cv": cv, **{f"{k}_{t}": round(s[k][i], 2) for k in s for i, t in enumerate(("mean", "ci"))},
                        "breakeven_mbps_4s": be(replace(p, cv=cv), rng)})
    for cl in (0.5, 1.0, 2.0, 4.0, 8.0):
        q = replace(p, cloud_infer_s=cl)
        s = ee.mc_stats(q, rng, n, reps)
        cl_rows.append({"cloud_infer_s": cl, **{f"{k}_{t}": round(s[k][i], 2) for k in s for i, t in enumerate(("mean", "ci"))},
                        "breakeven_mbps": be(q, rng)})
    for po in (0.03, 0.04, 0.045, 0.05, 0.055, 0.06, 0.07):
        s = ee.mc_stats(replace(p, wan_mbps=50, outage_prob=po), rng, n, reps)
        out_rows.append({"outage_prob": po, **{f"{k}_{t}": round(s[k][i], 2) for k in ("c50", "c95") for i, t in enumerate(("mean", "ci"))}})
    return cv_rows, cl_rows, out_rows


# ---------------------------------------------------------------- X4 seeds
def x4(p, n, reps, nseeds=20):
    ss = np.random.SeedSequence(2026)
    acc = {k: [] for k in ("e50", "e95", "c50", "c95")}
    for child in ss.spawn(nseeds):
        s = ee.mc_stats(p, np.random.default_rng(child), n, reps)
        for k in acc:
            acc[k].append(s[k][0])
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1)), float(min(v)), float(max(v))) for k, v in acc.items()}


# ---------------------------------------------------------------- X5 exact per-study upload fraction
BAD_DESC = None


def select_series(rows, min_slices=30):
    """Series chosen by the edge pipeline's rule (01_dicom_to_nifti.py): CT, >= min_slices images, axial
    (|normal_z| >= 0.9), not a scout/MIP/etc., earliest study date, ORIGINAL first, thickness closest to 5 mm,
    most slices. Returns the chosen row or None."""
    import re
    bad = re.compile(r"scout|topogram|localizer|smart ?prep|\bmip\b|survey", re.I)
    c = []
    for r in rows:
        try:
            th = float(r["slice_thickness"])
        except ValueError:
            th = 99.0
        if (r["modality"] == "CT" and int(r["n_images"]) >= min_slices and r["normal_z"] != ""
                and float(r["normal_z"]) >= 0.9 and not bad.search(r["description"])
                and "LOCALIZER" not in r["image_type"].upper()):
            c.append((r, th))
    if not c:
        return None
    d = lambda r: r["study_date"] if r["study_date"] != "-" else "99999999"
    first = min(d(r) for r, _ in c)
    pool = [(r, th) for r, th in c if d(r) == first]
    return min(pool, key=lambda t: ("ORIGINAL" not in t[0]["image_type"].upper(), abs(t[1] - 5.0), -int(t[0]["n_images"])))[0]


def read_fractions(series_csv, manifest_csv, min_slices=30):
    from collections import defaultdict
    by = defaultdict(list)
    with open(series_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by[r["study"]].append(r)
    with open(manifest_csv) as f:
        man = [(r["study"], float(r["size_mb"])) for r in csv.DictReader(f)]
    mb, fr, miss = [], [], []
    for st, size in man:
        ch = select_series(by[st], min_slices)
        tot = sum(float(r["size_mb"]) for r in by[st])
        if ch is None:
            miss.append(st); fr.append(1.0)          # no series passes the rule: whole folder would be uploaded
        else:
            fr.append(float(ch["size_mb"]) / tot)
        mb.append(size)
    return np.array(mb), np.array(fr), miss


def x5(p, mb_all, f_all, n, reps, seed=2027):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    rows = []
    for label, use_f in (("whole folder (f = 1)", False), ("measured per-study fraction", True)):
        acc = {k: [] for k in ("e50", "e95", "c50", "c95")}
        for _ in range(reps):
            i = rng.integers(0, len(mb_all), n)
            mb = mb_all[i]; f = f_all[i] if use_f else np.ones(n)
            lan = (mb * 8 / p.lan_mbps + 0.001) * rng.uniform(0.9, 1.4, n)
            em = edge_time(mb)
            inf_e = edge_draw(em, p, rng)
            inf_c = np.maximum(0.01, rng.normal(p.cloud_infer_s, p.cloud_infer_s * p.cv, n))
            wan = (f * mb * 8 / p.wan_mbps + p.rtt_ms / 1000) * rng.uniform(0.9, 1.4, n)
            wait = np.where(rng.random(n) < p.outage_prob, rng.uniform(*p.outage_s, n), 0.0)
            ret = p.rtt_ms / 1000 * rng.uniform(0.9, 1.4, n)
            e = p.overhead_s + lan + inf_e
            c = p.overhead_s + lan + wan + wait + inf_c + ret
            acc["e50"].append(np.median(e)); acc["e95"].append(pct(e, 95))
            acc["c50"].append(np.median(c)); acc["c95"].append(pct(c, 95))
        rows.append({"upload": label, **{f"{k}_{t}": round(x, 2) for k, v in acc.items() for t, x in zip(("mean", "ci"), mean_ci(v))}})
    return rows


# ---------------------------------------------------------------- X0 study-size table, X6 cold start
def x0(p, seed=2028):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    rows = []
    for mb in (30.0, 111.8, 515.0, 1610.0):
        em = float(edge_time(mb))
        q = replace(p, study_mb=mb, edge_infer_s=round(em, 1))
        s = ee.mc_stats(q, rng, 100000, 1)
        rows.append({"study_mb": mb, "edge_pipeline_s": round(em, 1),
                     "e50": round(s["e50"][0], 1), "e95": round(s["e95"][0], 1),
                     "c50": round(s["c50"][0], 1), "c95": round(s["c95"][0], 1),
                     "breakeven_4s": be(q, rng), "breakeven_0.5s": be(replace(q, cloud_infer_s=0.5), rng)})
    return rows


def x6(p, mb_all, f_all, n, reps, seed=2029):
    """Every visit starts a fresh process (cold call, no warm model or file cache): edge p50/p95 vs the
    selected-series cloud path."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    acc = {k: [] for k in ("w50", "w95", "k50", "k95", "c50", "c95")}
    for _ in range(reps):
        i = rng.integers(0, len(mb_all), n); mb = mb_all[i]; f = f_all[i]
        lan = (mb * 8 / p.lan_mbps + 0.001) * rng.uniform(0.9, 1.4, n)
        warm = edge_draw(edge_time(mb), p, rng)
        cold = cold_time(mb) * np.exp(rng.normal(0.0, COLD["sig"], n))
        inf_c = np.maximum(0.01, rng.normal(p.cloud_infer_s, p.cloud_infer_s * p.cv, n))
        wan = (f * mb * 8 / p.wan_mbps + p.rtt_ms / 1000) * rng.uniform(0.9, 1.4, n)
        wait = np.where(rng.random(n) < p.outage_prob, rng.uniform(*p.outage_s, n), 0.0)
        ret = p.rtt_ms / 1000 * rng.uniform(0.9, 1.4, n)
        w = p.overhead_s + lan + warm; k = p.overhead_s + lan + cold
        c = p.overhead_s + lan + wan + wait + inf_c + ret
        for key, v in (("w", w), ("k", k), ("c", c)):
            acc[key + "50"].append(np.median(v)); acc[key + "95"].append(pct(v, 95))
    return {k: mean_ci(v) for k, v in acc.items()}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="study_manifest.csv")
    ap.add_argument("--out", default="results_ext")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--series-manifest", default=None, help="series_manifest_v2.csv (optional; adds the X5 exact-fraction analysis)")
    ap.add_argument("--min-slices", type=int, default=30)
    ap.add_argument("--edge-timings", default=None, help="edge_timings_raw.csv (30-study benchmark); replaces the 4-point interpolation")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sizes = read_manifest(a.manifest)
    p = ee.P(study_mb=111.8, wan_mbps=21.2, rtt_ms=49.8, outage_prob=0.05, edge_infer_s=6.5, cloud_infer_s=4.0)
    if a.edge_timings:
        load_timings(a.edge_timings)
        p = replace(p, edge_infer_s=round(float(edge_time(111.8)), 1))
    rng = np.random.default_rng(a.seed)

    r1 = x1(p, sizes, rng, 1000, 20)
    r2 = x2(p, sizes, rng, 3000, 8)
    cv, cl, ou = x3(p, rng, 1000, 20)
    r4 = x4(p, 1000, 20)
    for name, rows in (("x1_mixed_size", r1), ("x2_mixed_load", r2), ("x3_cv", cv), ("x3_cloud_infer", cl), ("x3_outage_boundary", ou)):
        write_csv(out / f"{name}.csv", rows)

    # capacities with the mixed distribution
    et = edge_time(sizes)
    cap_edge = 3600 / et.mean()
    cap_up = 3600 / (sizes.mean() * 8 / p.wan_mbps * 1.15)
    L = ["# Extended analysis (simulated)", "",
         f"Sizes resampled from {len(sizes)} study folders (mean {sizes.mean():.1f} MB, median {np.median(sizes):.1f} MB). " +
         (f"Edge pipeline time from the log-log fit time = {np.exp(EDGE['a']):.3f} x MB^{EDGE['b']:.3f} to the warm means of {EDGE['n']} measured studies (residual SD of log time {EDGE['res']:.2f}, mean within-study CV {EDGE['cvw']:.2f}); mean edge time over the distribution = {et.mean():.1f} s. " if EDGE["a"] is not None else f"Edge pipeline time interpolated (log-log) from 4 measured points; mean edge time over the distribution = {et.mean():.1f} s. ") +
         f"Cloud: 21.2 Mbps, RTT 49.8 ms, 5% outages, assumed {p.cloud_infer_s:g} s cloud inference.", "",
         f"Capacity with mixed sizes: edge (1 worker) {cap_edge:.0f} visits/h; shared uplink {cap_up:.0f} visits/h.", "",
         "## X1 mixed-size latency (1000 visits x 20 repeats; mean +- 95% CI over repeats, s)", "",
         "| Upload fraction | Edge p50 | Edge p95 | Cloud p50 | Cloud p95 | Edge mean | Cloud mean |", "|---|---|---|---|---|---|---|"]
    for r in r1:
        f = lambda k: f"{r[k+'_mean']:.1f} \u00b1 {r[k+'_ci']:.1f}"
        L.append(f"| {r['upload_fraction']:g} | {f('e50')} | {f('e95')} | {f('c50')} | {f('c95')} | {f('em')} | {f('cm')} |")
    L += ["", "## X2 mixed-size load, edge with k workers vs shared-uplink cloud (3000 visits x 8 repeats, first 10% discarded, no outages)", "",
          "| Arrivals/h | Edge k=1 p50/p95 | Edge k=2 p50/p95 | Edge k=4 p50/p95 | Cloud p50/p95 |", "|---|---|---|---|---|"]
    for r in r2:
        L.append(f"| {r['arrivals_per_hour']} | {r['edge_k1_p50']} / {r['edge_k1_p95']} | {r['edge_k2_p50']} / {r['edge_k2_p95']} | "
                 f"{r['edge_k4_p50']} / {r['edge_k4_p95']} | {r['cloud_p50']} / {r['cloud_p95']} |")
    L += ["", "## X3a CV sensitivity (112 MB study, 21.2 Mbps; s)", "", "| CV | Edge p50 | Edge p95 | Cloud p50 | Cloud p95 | Break-even (Mbps) |", "|---|---|---|---|---|---|"]
    for r in cv:
        L.append(f"| {r['cv']} | {r['e50_mean']} | {r['e95_mean']} \u00b1 {r['e95_ci']} | {r['c50_mean']} | {r['c95_mean']} \u00b1 {r['c95_ci']} | {r['breakeven_mbps_4s']} |")
    L += ["", "## X3b cloud inference time (112 MB, 21.2 Mbps; s)", "", "| Cloud inference (s) | Cloud p50 | Cloud p95 | Break-even (Mbps) |", "|---|---|---|---|"]
    for r in cl:
        L.append(f"| {r['cloud_infer_s']:g} | {r['c50_mean']} | {r['c95_mean']} \u00b1 {r['c95_ci']} | {r['breakeven_mbps']} |")
    L += ["", "## X3c cloud p95 near the 5% outage boundary (50 Mbps; s)", "", "| Outage prob | Cloud p50 | Cloud p95 |", "|---|---|---|"]
    for r in ou:
        L.append(f"| {100*r['outage_prob']:g}% | {r['c50_mean']} | {r['c95_mean']} \u00b1 {r['c95_ci']} |")
    L += ["", "## X4 20 independent master seeds, headline configuration (each = 1000 visits x 20 repeats)", "", "| Metric | mean over seeds | SD | min | max |", "|---|---|---|---|---|"]
    for k, lab in (("e50", "Edge p50"), ("e95", "Edge p95"), ("c50", "Cloud p50"), ("c95", "Cloud p95")):
        m, s, lo, hi = r4[k]
        L.append(f"| {lab} | {m:.1f} | {s:.2f} | {lo:.1f} | {hi:.1f} |")
    if a.series_manifest:
        mb5, f5, miss = read_fractions(a.series_manifest, a.manifest, a.min_slices)
        r5 = x5(p, mb5, f5, 1000, 20)
        write_csv(out / "x5_measured_fraction.csv", r5)
        write_csv(out / "x5_study_fractions.csv", [{"study": i, "size_mb": m, "upload_fraction": round(f, 4)} for i, (m, f) in enumerate(zip(mb5, f5))])
        L += ["", f"## X5 measured per-study upload fraction (selected series size / study folder size; rule of 01_dicom_to_nifti.py, MIN_SLICES={a.min_slices}; 1000 visits x 20 repeats; s)", "",
              f"Fraction over {len(f5)} studies: median {np.median(f5):.2f}, p10 {np.percentile(f5,10):.2f}, p90 {np.percentile(f5,90):.2f}, min {f5.min():.3f}, max {f5.max():.2f}. "
              f"Studies with no series passing the rule (whole folder assumed uploaded): {len(miss)}.", "",
              "| Upload | Edge p50 | Edge p95 | Cloud p50 | Cloud p95 |", "|---|---|---|---|---|"]
        for r in r5:
            f = lambda k: f"{r[k+'_mean']:.1f} \u00b1 {r[k+'_ci']:.1f}"
            L.append(f"| {r['upload']} | {f('e50')} | {f('e95')} | {f('c50')} | {f('c95')} |")
        if a.edge_timings:
            r6 = x6(p, mb5, f5, 1000, 20)
            L += ["", "## X6 cold start on every visit (edge, fresh process each visit) vs warm edge and the selected-series cloud (1000 visits x 20 repeats; s)", "",
                  "| Path | p50 | p95 |", "|---|---|---|"]
            for lab, k in (("Edge warm", "w"), ("Edge cold (every visit)", "k"), ("Cloud, selected series", "c")):
                f = lambda q: f"{r6[k+q][0]:.1f} \u00b1 {r6[k+q][1]:.1f}"
                L.append(f"| {lab} | {f('50')} | {f('95')} |")
            write_csv(out / "x6_cold_start.csv", [{"path": lab, "p50": round(r6[k+'50'][0], 2), "p95": round(r6[k+'95'][0], 2)} for lab, k in (("edge_warm","w"),("edge_cold","k"),("cloud_selected_series","c"))])
    if a.edge_timings:
        r0 = x0(p)
        write_csv(out / "x0_study_size.csv", r0)
        L += ["", "## X0 study-size dependence at 21.2 Mbps (100 000 visits per row, 5% outages; edge time from the fit)", "",
              "| Study size (MB) | Edge pipeline (s) | Edge p50 / p95 | Cloud p50 / p95 | Break-even 4 s / 0.5 s cloud inference (Mbps) |", "|---|---|---|---|---|"]
        for r in r0:
            L.append(f"| {r['study_mb']:g} | {r['edge_pipeline_s']} | {r['e50']} / {r['e95']} | {r['c50']} / {r['c95']} | {r['breakeven_4s']} / {r['breakeven_0.5s']} |")
    (out / "RESULTS_ext.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
