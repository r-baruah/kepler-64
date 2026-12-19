# Behavioral Audit: Did Physics Accidentally Invent Chess?

Self-play from the starting position (zero opening book, 200 games per universe at depth 4, first 6 plies randomized within `0.15 ku`, seed `20261218`).

| Universe | Castling % | O-O / O-O-O | Avg castle ply | Center @ m10 | Minors dev @ m10 (of 4) | Early Q % | B/N @ m20 | Draw % | Avg plies | Top 1st move |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Home (Gen 4) | 27.3% | 46/63 | 29.1 | 1.68 | 2.02 | 71.5% | 1.02 | 16.5% | 117.6 | `e2e3` (70) |
| Material only | 0.5% | 0/2 | 52.0 | 1.01 | 1.05 | 8.8% | 0.97 | 33.0% | 108.4 | `d2d4` (19) |
| Hunger (accretion) | 20.8% | 45/38 | 33.5 | 2.15 | 1.86 | 70.5% | 1.03 | 11.0% | 97.5 | `e2e3` (70) |
| Roche (strong king) | 22.2% | 32/57 | 29.2 | 1.72 | 2.10 | 69.2% | 1.06 | 15.5% | 109.0 | `e2e3` (70) |
| Undertow (tidal load) | 21.8% | 36/51 | 29.8 | 1.41 | 2.16 | 89.8% | 1.27 | 32.0% | 122.9 | `e2e3` (102) |
| Anti-Gravity | 12.0% | 43/5 | 18.2 | 0.89 | 2.02 | 2.5% | 1.07 | 57.5% | 140.3 | `f2f3` (57) |
| Equal Mass (N=B=R=Q=4.43) | 25.0% | 56/44 | 26.4 | 1.72 | 2.56 | 18.0% | 1.08 | 13.0% | 99.6 | `b2b3` (37) |
| Vacuum (sigma = 0) | 37.2% | 33/116 | 23.0 | 1.97 | 2.30 | 43.0% | 1.37 | 20.0% | 110.1 | `e2e3` (102) |
| Short-Sighted (c = 1) | 17.5% | 36/34 | 26.1 | 1.70 | 2.10 | 92.0% | 1.12 | 22.0% | 124.2 | `e2e3` (57) |
