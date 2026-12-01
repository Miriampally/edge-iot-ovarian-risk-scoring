#!/usr/bin/env python3
"""Cold- and warm-start timing of the edge pipeline on many studies.
Usage:
    python benchmark_edge_timings.py --study-dir "D:\\...\\TCGA-OV" --manifest study_manifest.csv ^
        --model my_pipeline.py:run_study --n 30 --warm-runs 3 --out edge_timings_raw.csv
cold = a FRESH Python process imports the pipeline and processes the study once;
warm = in one long-lived process, one untimed probe call, then --warm-runs timed calls.
Studies are chosen evenly across the size distribution, then run in a shuffled (seeded) order.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, random, statistics, subprocess, sys, time
from pathlib import Path


def load_func(spec: str):
    file, func = spec.rsplit(":", 1)
    s = importlib.util.spec_from_file_location("user_model", file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return getattr(m, func)


def child(model: str, path: str) -> None:
    t0 = time.perf_counter(); f = load_func(model); imp = time.perf_counter() - t0
    t1 = time.perf_counter(); f(path); call = time.perf_counter() - t1
    print("RESULT " + json.dumps({"import_s": imp, "call_s": call}))


def pick(rows, n, exclude):
    rows = sorted((r for r in rows if r["study"] not in exclude), key=lambda r: float(r["size_mb"]))
    if n >= len(rows):
        return rows
    idx = sorted({round(i * (len(rows) - 1) / (n - 1)) for i in range(n)})
    return [rows[i] for i in idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-dir"); ap.add_argument("--manifest"); ap.add_argument("--model")
    ap.add_argument("--n", type=int, default=30); ap.add_argument("--warm-runs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--out", default="edge_timings_raw.csv")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--_child", action="store_true"); ap.add_argument("--path")
    a = ap.parse_args()
    if a._child:
        return child(a.model, a.path)
    for need in ("study_dir", "manifest", "model"):
        if not getattr(a, need):
            sys.exit(f"--{need.replace('_', '-')} is required")

    rows = list(csv.DictReader(open(a.manifest)))
    chosen = pick(rows, a.n, {x.strip() for x in a.exclude.split(",") if x.strip()})
    order = chosen[:]; random.Random(a.seed).shuffle(order)
    print(f"{len(chosen)} studies, {min(float(r['size_mb']) for r in chosen):.0f}-"
          f"{max(float(r['size_mb']) for r in chosen):.0f} MB; cold = fresh process, warm = {a.warm_runs} runs after a probe")

    out = []
    for i, r in enumerate(order, 1):
        p = str(Path(a.study_dir) / r["study"])
        res = subprocess.run([sys.executable, __file__, "--_child", "--model", a.model, "--path", p],
                             capture_output=True, text=True)
        line = next((l for l in res.stdout.splitlines() if l.startswith("RESULT ")), None)
        if res.returncode != 0 or line is None:
            print(f"  cold FAILED {r['study']}: {res.stderr.strip()[-150:]}"); continue
        d = json.loads(line[7:])
        out.append({"study": r["study"], "size_mb": r["size_mb"], "mode": "cold", "run": 1,
                    "seconds": round(d["call_s"], 3), "import_s": round(d["import_s"], 3)})
        print(f"  cold {i}/{len(order)} {r['study']} {r['size_mb']} MB: {d['call_s']:.1f} s", end="\r", flush=True)
    print()
    f = load_func(a.model)
    for i, r in enumerate(order, 1):
        p = str(Path(a.study_dir) / r["study"])
        try:
            f(p)
        except Exception as e:
            print(f"  warm FAILED {r['study']}: {str(e)[:120]}"); continue
        for k in range(1, a.warm_runs + 1):
            t0 = time.perf_counter(); f(p)
            out.append({"study": r["study"], "size_mb": r["size_mb"], "mode": "warm", "run": k,
                        "seconds": round(time.perf_counter() - t0, 3), "import_s": ""})
        print(f"  warm {i}/{len(order)} {r['study']}", end="\r", flush=True)
    print()
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["study", "size_mb", "mode", "run", "seconds", "import_s"])
        w.writeheader(); w.writerows(out)

    def summ(mode):
        rs = sorted((float(o["size_mb"]), o["seconds"]) for o in out if o["mode"] == mode)
        k = max(1, len(rs) // 3)
        for name, part in (("smallest third", rs[:k]), ("middle third", rs[k:2 * k]), ("largest third", rs[2 * k:])):
            if part:
                v = [x[1] for x in part]
                print(f"  {mode:5s} {name:15s} n={len(v):3d} mean {statistics.mean(v):6.1f} s  "
                      f"p95 {sorted(v)[min(len(v) - 1, int(.95 * len(v)))]:6.1f} s  "
                      f"cv {statistics.stdev(v) / statistics.mean(v) if len(v) > 1 else 0:.2f}")
    print("\nSummary"); summ("cold"); summ("warm")
    imps = [o["import_s"] for o in out if o["mode"] == "cold"]
    if imps:
        print(f"  model import/load in a fresh process: median {statistics.median(imps):.1f} s")
    print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()