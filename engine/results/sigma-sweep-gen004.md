# Gauss's Law Phase Curve: Flux Spreading (`sigma`) Sweep on Gen 4

Six values of flux spreading `sigma` played against Home (`gen-004`, `sigma = 0.5765`) over 2,000 deterministic games each at depth 4 (`12,000` games total, GitHub Actions `r-baruah/kepler-64-compute`, determinism gate D8 passed).

| `sigma` | Physical meaning | W / D / L | Elo vs. Home [95% CI] |
|---:|---|---|---:|
| `0.00` | No spreading (every reached square gets full pull) | 194 / 99 / 1707 | -343.3 [-366.7, -322.0] |
| `0.20` | Weak spreading | 483 / 120 / 1397 | -171.5 [-188.6, -155.1] |
| `0.40` | Partial spreading | 715 / 253 / 1032 | -55.5 [-70.0, -41.2] |
| **`0.577`** | **Home (measured by self-play)** | — | **`0.0`** |
| `0.75` | Stronger spreading | 843 / 277 / 880 | -6.4 [-20.4, +7.5] |
| `0.90` | Near-conserved flux | 674 / 222 / 1104 | -75.9 [-91.2, -60.9] |
| `1.00` | Exact Gauss flux conservation | 559 / 190 / 1251 | -125.4 [-141.0, -110.2] |
