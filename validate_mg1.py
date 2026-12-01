#!/usr/bin/env python3
"""Analytic check of the queueing part of edge_experiments_ext.py (X2): M/G/1 Pollaczek-Khinchine mean times versus the
simulated mean time to result of queue_mixed() (1 edge worker; shared FIFO uplink).
Usage: python validate_mg1.py --manifest data\study_manifest.csv --edge-timings data\edge_timings_raw.csv --out out\mg1"""
import argparse, csv
from dataclasses import replace
from pathlib import Path
import numpy as np
import edge_experiments as ee
import edge_experiments_ext as x


def pk(lam_s, m1, m2):
    """M/G/1 mean sojourn time (waiting + service), seconds; infinite if rho >= 1."""
    rho = lam_s * m1
    return np.inf if rho >= 1 else m1 + lam_s * m2 / (2 * (1 - rho)), rho

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--edge-timings", required=True)
    ap.add_argument("--out", default="results_mg1"); ap.add_argument("--n", type=int, default=1000000); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sizes = x.read_manifest(a.manifest); x.load_timings(a.edge_timings)
    p = ee.P(study_mb=111.8, wan_mbps=21.2, rtt_ms=49.8, outage_prob=0.05, edge_infer_s=6.5, cloud_infer_s=4.0)
    sig = x.EDGE["sig"]; em = x.edge_time(sizes)
    e1, e2 = float(np.mean(em)) * np.exp(sig ** 2 / 2), float(np.mean(em ** 2)) * np.exp(2 * sig ** 2)   # lognormal service
    U1, U2 = 1.15, (1.4 ** 3 - 0.9 ** 3) / (3 * 0.5)                                                      # U[0.9,1.4]
    s = sizes * 8 / p.wan_mbps
    u1, u2 = float(np.mean(s)) * U1, float(np.mean(s ** 2)) * U2
    lan = float(np.mean(sizes * 8 / p.lan_mbps + 0.001)) * U1
    const_e = p.overhead_s + lan
    const_c = p.overhead_s + lan + p.rtt_ms / 1000 + p.cloud_infer_s + p.rtt_ms / 1000 * U1
    rng = np.random.default_rng(a.seed); rows = []
    for name, lams, m1, m2, const, which in (("edge (1 worker)", (50, 100, 300, 500, 600, 650), e1, e2, const_e, 0),
                                              ("shared uplink (cloud path)", (5, 10, 20, 30, 35, 38), u1, u2, const_c, 1)):
        for lam in lams:
            w, rho = pk(lam / 3600, m1, m2)
            e, c = x.queue_mixed(p, sizes, lam, a.n, 1, rng)
            sim = float((e if which == 0 else c).mean())
            th = const + w
            rows.append({"path": name, "arrivals_per_hour": lam, "rho": round(rho, 3), "analytic_mean_s": round(th, 2),
                         "simulated_mean_s": round(sim, 2), "rel_diff_pct": round(100 * (sim - th) / th, 2)})
    with open(out / "mg1_validation.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    L = ["# M/G/1 check of the queueing simulation (mean time to result, s)", "",
         f"Edge service: E[S] = {e1:.2f} s, E[S^2] = {e2:.1f} s^2 (log-normal around the fitted time, sigma {sig:.3f}); capacity {3600/e1:.0f} visits/h. "
         f"Uplink service: E[S] = {u1:.2f} s, E[S^2] = {u2:.1f} s^2; capacity {3600/u1:.0f} visits/h. "
         f"Simulation: {a.n} visits per row, first 10% discarded, one seed.", "",
         "| Path | Arrivals/h | Utilisation | Analytic mean | Simulated mean | Difference (%) |", "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['path']} | {r['arrivals_per_hour']} | {r['rho']} | {r['analytic_mean_s']} | {r['simulated_mean_s']} | {r['rel_diff_pct']} |")
    (out / "MG1_VALIDATION.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()