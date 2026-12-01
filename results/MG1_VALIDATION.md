# M/G/1 check of the queueing simulation (mean time to result, s)

Edge service: E[S] = 5.06 s, E[S^2] = 28.3 s^2 (log-normal around the fitted time, sigma 0.224); capacity 711 visits/h. Uplink service: E[S] = 85.89 s, E[S^2] = 18111.4 s^2; capacity 42 visits/h. Simulation: 1000000 visits per row, first 10% discarded, one seed.

| Path | Arrivals/h | Utilisation | Analytic mean | Simulated mean | Difference (%) |
|---|---|---|---|---|---|
| edge (1 worker) | 50 | 0.07 | 7.15 | 7.15 | 0.01 |
| edge (1 worker) | 100 | 0.141 | 7.39 | 7.39 | -0.01 |
| edge (1 worker) | 300 | 0.422 | 8.98 | 8.96 | -0.13 |
| edge (1 worker) | 500 | 0.703 | 13.56 | 13.55 | -0.06 |
| edge (1 worker) | 600 | 0.844 | 22.06 | 21.99 | -0.33 |
| edge (1 worker) | 650 | 0.915 | 36.8 | 37.26 | 1.26 |
| shared uplink (cloud path) | 5 | 0.119 | 106.15 | 105.86 | -0.27 |
| shared uplink (cloud path) | 10 | 0.239 | 124.91 | 124.58 | -0.26 |
| shared uplink (cloud path) | 20 | 0.477 | 188.09 | 187.45 | -0.34 |
| shared uplink (cloud path) | 30 | 0.716 | 357.35 | 360.34 | 0.84 |
| shared uplink (cloud path) | 35 | 0.835 | 625.58 | 617.97 | -1.22 |
| shared uplink (cloud path) | 38 | 0.907 | 1115.43 | 1098.83 | -1.49 |
