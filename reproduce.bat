@echo off
cd /d "%~dp0"
python edge_experiments.py --out out\main --seed 1 --study-mb 112 --wan-mbps 21.2 --rtt-ms 49.8 --edge-infer-s 4.6 --cloud-infer-s 4.0 --slow-edge-s 10.7
python edge_experiments_ext.py --manifest data\study_manifest.csv --series-manifest data\series_manifest_v2.csv --edge-timings data\edge_timings_raw.csv --out out\ext --seed 1
python make_paper_figures.py --main out\main --ext out\ext --timings data\edge_timings_raw.csv --out out\figurespython validate_mg1.py --manifest data\study_manifest.csv --edge-timings data\edge_timings_raw.csv --out out\mg1
