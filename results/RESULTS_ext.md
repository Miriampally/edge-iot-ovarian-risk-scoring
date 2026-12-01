# Extended analysis (simulated)

Sizes resampled from 143 study folders (mean 197.9 MB, median 111.8 MB). Edge pipeline time from the log-log fit time = 1.448 x MB^0.247 to the warm means of 30 measured studies (residual SD of log time 0.21, mean within-study CV 0.08); mean edge time over the distribution = 4.9 s. Cloud: 21.2 Mbps, RTT 49.8 ms, 5% outages, assumed 4 s cloud inference.

Capacity with mixed sizes: edge (1 worker) 729 visits/h; shared uplink 42 visits/h.

## X1 mixed-size latency (1000 visits x 20 repeats; mean +- 95% CI over repeats, s)

| Upload fraction | Edge p50 | Edge p95 | Cloud p50 | Cloud p95 | Edge mean | Cloud mean |
|---|---|---|---|---|---|---|
| 1 | 6.0 ± 0.0 | 14.9 ± 0.4 | 57.7 ± 0.7 | 443.6 ± 8.6 | 7.0 ± 0.1 | 109.8 ± 2.2 |
| 0.5 | 6.0 ± 0.0 | 14.6 ± 0.3 | 31.5 ± 0.3 | 260.4 ± 9.4 | 7.0 ± 0.0 | 66.4 ± 1.2 |
| 0.25 | 6.0 ± 0.0 | 14.6 ± 0.4 | 18.3 ± 0.2 | 155.6 ± 11.5 | 6.9 ± 0.0 | 43.4 ± 1.3 |
| 0.1 | 6.0 ± 0.0 | 14.5 ± 0.4 | 10.5 ± 0.1 | 92.3 ± 10.6 | 6.9 ± 0.1 | 30.4 ± 0.9 |

## X2 mixed-size load, edge with k workers vs shared-uplink cloud (3000 visits x 8 repeats, first 10% discarded, no outages)

| Arrivals/h | Edge k=1 p50/p95 | Edge k=2 p50/p95 | Edge k=4 p50/p95 | Cloud p50/p95 |
|---|---|---|---|---|
| 10 | 6.1 / 14.8 | 6.0 / 14.1 | 6.0 / 14.6 | 70.3 / 445.7 |
| 30 | 6.1 / 14.8 | 6.0 / 14.5 | 6.0 / 14.6 | 212.8 / 1097.9 |
| 50 | 6.2 / 15.4 | 6.1 / 14.9 | 6.1 / 14.2 | 23752.1 / 41682.4 |
| 100 | 6.4 / 15.5 | 6.0 / 14.9 | 6.0 / 14.9 | 80330.3 / 140174.2 |
| 300 | 7.6 / 19.4 | 6.2 / 15.1 | 6.0 / 14.3 | 119848.6 / 209779.2 |
| 400 | 8.7 / 23.1 | 6.2 / 14.6 | 6.0 / 14.5 | 127746.8 / 218868.7 |
| 500 | 10.8 / 32.6 | 6.4 / 15.4 | 6.0 / 14.7 | 129359.6 / 227206.5 |
| 800 | 992.3 / 1645.8 | 7.2 / 17.5 | 6.1 / 14.9 | 135601.6 / 235414.2 |

## X3a CV sensitivity (112 MB study, 21.2 Mbps; s)

| CV | Edge p50 | Edge p95 | Cloud p50 | Cloud p95 | Break-even (Mbps) |
|---|---|---|---|---|---|
| 0.05 | 5.68 | 6.12 ± 0.01 | 54.2 | 110.37 ± 26.35 | >2000 |
| 0.15 | 5.68 | 6.83 ± 0.02 | 54.36 | 136.7 ± 22.55 | >2000 |
| 0.3 | 5.68 | 7.94 ± 0.04 | 54.33 | 134.33 ± 24.26 | >2000 |
| 0.5 | 5.67 | 9.43 ± 0.05 | 54.21 | 114.11 ± 22.27 | >2000 |

## X3b cloud inference time (112 MB, 21.2 Mbps; s)

| Cloud inference (s) | Cloud p50 | Cloud p95 | Break-even (Mbps) |
|---|---|---|---|
| 0.5 | 50.69 | 88.45 ± 22.29 | 261 |
| 1 | 51.29 | 118.69 ± 26.71 | 300 |
| 2 | 52.12 | 100.85 ± 20.08 | 420 |
| 4 | 54.37 | 109.09 ± 25.66 | >2000 |
| 8 | 58.34 | 122.16 ± 26.08 | >2000 |

## X3c cloud p95 near the 5% outage boundary (50 Mbps; s)

| Outage prob | Cloud p50 | Cloud p95 |
|---|---|---|
| 3% | 25.88 | 30.39 ± 0.06 |
| 4% | 25.99 | 36.48 ± 11.61 |
| 4.5% | 25.97 | 49.04 ± 16.88 |
| 5% | 25.95 | 86.99 ± 34.71 |
| 5.5% | 26.01 | 131.94 ± 33.0 |
| 6% | 26.06 | 182.41 ± 30.99 |
| 7% | 26.06 | 238.46 ± 22.72 |

## X4 20 independent master seeds, headline configuration (each = 1000 visits x 20 repeats)

| Metric | mean over seeds | SD | min | max |
|---|---|---|---|---|
| Edge p50 | 5.7 | 0.01 | 5.7 | 5.7 |
| Edge p95 | 6.8 | 0.01 | 6.8 | 6.9 |
| Cloud p50 | 54.3 | 0.11 | 54.1 | 54.4 |
| Cloud p95 | 108.8 | 11.29 | 83.1 | 131.0 |

## X5 measured per-study upload fraction (selected series size / study folder size; rule of 01_dicom_to_nifti.py, MIN_SLICES=30; 1000 visits x 20 repeats; s)

Fraction over 143 studies: median 0.47, p10 0.15, p90 0.94, min 0.027, max 1.00. Studies with no series passing the rule (whole folder assumed uploaded): 1.

| Upload | Edge p50 | Edge p95 | Cloud p50 | Cloud p95 |
|---|---|---|---|---|
| whole folder (f = 1) | 6.0 ± 0.1 | 14.7 ± 0.4 | 57.6 ± 0.9 | 438.4 ± 10.2 |
| measured per-study fraction | 6.0 ± 0.1 | 14.3 ± 0.5 | 28.4 ± 0.1 | 104.0 ± 25.1 |

## X6 cold start on every visit (edge, fresh process each visit) vs warm edge and the selected-series cloud (1000 visits x 20 repeats; s)

| Path | p50 | p95 |
|---|---|---|
| Edge warm | 6.0 ± 0.0 | 14.5 ± 0.5 |
| Edge cold (every visit) | 18.3 ± 0.1 | 55.0 ± 1.3 |
| Cloud, selected series | 28.4 ± 0.2 | 84.9 ± 17.7 |

## X0 study-size dependence at 21.2 Mbps (100 000 visits per row, 5% outages; edge time from the fit)

| Study size (MB) | Edge pipeline (s) | Edge p50 / p95 | Cloud p50 / p95 | Break-even 4 s / 0.5 s cloud inference (Mbps) |
|---|---|---|---|---|
| 30 | 3.3 | 3.6 / 4.4 | 17.6 / 96.8 | >2000 / 104 |
| 111.8 | 4.6 | 5.7 / 6.8 | 54.2 / 65.4 | >2000 / 261 |
| 515 | 6.8 | 11.6 / 13.5 | 234.9 / 281.6 | 1817 / 776 |
| 1610 | 8.9 | 23.8 / 27.5 | 725.3 / 866.6 | >2000 / 1833 |
