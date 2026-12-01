#!/usr/bin/env python3
"""Regenerates Figs. 2 and 4 of the manuscript (Figs. 3 and 5 are fig_e5_breakeven.png and fig_e3_load.png from edge_experiments.py).
Usage: python make_paper_figures.py --main results_main --ext results_ext --timings edge_timings_raw.csv --out paper_figures"""
import argparse, csv
from collections import defaultdict
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import edge_experiments as ee
import edge_experiments_ext as x


def rows(p):
    with open(p) as f:
        def num(v):
            try: return float(v)
            except ValueError: return float('nan')
        return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def fig2(res):
    r1, r2 = rows(res / "e1_bandwidth.csv"), rows(res / "e2_outage.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    series = (("e50", ee.TEAL, "-", "o", "Edge, median"), ("e95", ee.TEAL, ":", "o", "Edge, 95th pct"),
              ("c50", ee.PURPLE, "--", "s", "Cloud, median"), ("c95", ee.PURPLE, "-.", "s", "Cloud, 95th pct"))
    x1 = [r["wan_mbps"] for r in r1]; x2 = [100 * r["outage_prob"] for r in r2]
    for key, c, ls, mk, lab in series:
        for ax, xs, rr in ((axs[0], x1, r1), (axs[1], x2, r2)):
            ee.band(ax, xs, [{f"{key}_mean": r[f"{key}_mean"], f"{key}_ci": r[f"{key}_ci"]} for r in rr], key, c, ls, mk, lab)
    axs[0].set_xscale("log"); axs[0].set_yscale("log"); axs[1].set_yscale("log")
    axs[0].set_xlabel("Uplink bandwidth (Mbps)"); axs[0].set_ylabel("Time to result (s)")
    axs[1].set_xlabel("WAN outage probability per visit (%) at 50 Mbps")
    axs[0].set_title("(a) Versus uplink bandwidth", fontsize=8); axs[1].set_title("(b) Versus outage probability", fontsize=8)
    axs[0].legend(frameon=False, loc="upper right")
    return fig

def fig4(ext, timings):
    w, c, mb = defaultdict(list), {}, {}
    for r in csv.DictReader(open(timings)):
        mb[r["study"]] = float(r["size_mb"])
        (w[r["study"]].append(float(r["seconds"])) if r["mode"] == "warm" else c.__setitem__(r["study"], float(r["seconds"])))
    st = sorted(w, key=lambda k: mb[k]); x.load_timings(timings)
    xs = np.array([mb[k] for k in st]); ym = np.array([np.mean(w[k]) for k in st])
    lo = ym - np.array([min(w[k]) for k in st]); hi = np.array([max(w[k]) for k in st]) - ym
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    a = axs[0]
    a.errorbar(xs, ym, yerr=[lo, hi], fmt="o", color=ee.TEAL, ms=3, capsize=1.5, lw=0.8, label="Warm (mean, min\u2013max of 3)")
    a.plot(xs, [c[k] for k in st], "^", mfc="none", color=ee.PURPLE, ms=3.5, label="Cold call (fresh process)")
    g = np.geomspace(30, 1610, 50); a.plot(g, x.edge_time(g), "-", color=ee.TEAL, lw=1.0, label="Fit to warm means")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("Study folder size (MB)"); a.set_ylabel("Edge pipeline time (s)")
    a.set_title("(a) Measured, CPU edge node, 30 studies", fontsize=8); a.legend(frameon=False, loc="upper left", fontsize=6)
    r0 = rows(ext / "x0_study_size.csv"); b = axs[1]; X = [r["study_mb"] for r in r0]
    for key, col, ls, mk, lab in (("e50", ee.TEAL, "-", "o", "Edge, median"), ("e95", ee.TEAL, ":", "o", "Edge, 95th pct"),
                                  ("c50", ee.PURPLE, "--", "s", "Cloud, median"), ("c95", ee.PURPLE, "-.", "s", "Cloud, 95th pct")):
        b.plot(X, [r[key] for r in r0], ls=ls, marker=mk, color=col, ms=3.5, lw=1.2, label=lab)
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlabel("Study size (MB)"); b.set_ylabel("Time to result (s)")
    b.set_title("(b) Simulated, 21.2 Mbps uplink", fontsize=8); b.legend(frameon=False, loc="upper left", fontsize=6)
    return fig

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--main", required=True); ap.add_argument("--ext", required=True)
    ap.add_argument("--timings", required=True); ap.add_argument("--out", default="paper_figures"); a = ap.parse_args()
    ee.style(); out = Path(a.out); out.mkdir(exist_ok=True)
    for name, fig in (("fig2_e1e2", fig2(Path(a.main))), ("fig4_pipeline", fig4(Path(a.ext), a.timings))):
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")