# Opening Probe: Physics vs. Move-Order Repertoire

## 1. Pure Physics Ranking of All 20 White First Moves (Home, static eval, zero search)

| Rank | Move | Static score (ku) | Held space (ku) | Binding (ku) |
|---:|---|---:|---:|---:|
| 1 | `e2e3` | +1.65 | +1.62 | +0.02 |
| 2 | `e2e4` | +1.40 | +1.41 | -0.01 |
| 3 | `d2d4` | +1.04 | +1.11 | -0.07 |
| 4 | `d2d3` | +0.89 | +0.91 | -0.02 |
| 5 | `c2c3` | +0.88 | +0.89 | -0.01 |
| 6 | `c2c4` | +0.63 | +0.62 | +0.01 |
| 7 | `g2g3` | +0.43 | +0.39 | +0.04 |
| 8 | `b2b3` | +0.43 | +0.39 | +0.04 |
| 9 | `b1c3` | +0.33 | +0.17 | +0.16 |
| 10 | `g2g4` | +0.32 | +0.31 | +0.01 |
| 11 | `b2b4` | +0.32 | +0.31 | +0.01 |
| 12 | `g1f3` | +0.28 | +0.18 | +0.10 |
| 13 | `g1h3` | +0.13 | +0.08 | +0.05 |
| 14 | `f2f3` | +0.11 | +0.04 | +0.06 |
| 15 | `a2a4` | +0.08 | +0.13 | -0.05 |
| 16 | `h2h4` | +0.08 | +0.13 | -0.05 |
| 17 | `f2f4` | +0.08 | +0.06 | +0.02 |
| 18 | `a2a3` | +0.07 | +0.04 | +0.04 |
| 19 | `h2h3` | +0.05 | +0.02 | +0.03 |
| 20 | `b1a3` | +0.01 | +0.01 | -0.00 |

## 2. Deterministic Search Choices Across Universes (depth 4 / depth 6)

| Universe | startpos | after 1.e4 | after 1.d4 | after 1.c4 | after 1.Nf3 |
|---|---|---|---|---|---|
| Home (Gen 4) | `e2e3` / `e2e3` | `d7d5` / `e7e6` | `e7e6` / `e7e6` | `d7d5` / `e7e6` | `e7e6` / `e7e6` |
| Material only | `a2a3` / `a2a3` | `a7a5` / `a7a5` | `a7a5` / `a7a5` | `a7a5` / `a7a5` | `a7a5` / `a7a5` |
| Anti-Gravity | `h2h3` / `h2h3` | `h7h6` / `h7h6` | `b8c6` / `b8c6` | `b8c6` / `b8c6` | `f7f6` / `b8c6` |
| Equal Mass | `e2e3` / `d2d4` | `e7e6` / `e7e6` | `e7e6` / `e7e6` | `d7d5` / `e7e6` | `e7e6` / `b8c6` |
| Vacuum (sigma=0) | `e2e3` / `d2d4` | `d7d5` / `e7e6` | `d7d5` / `d7d5` | `e7e5` / `d7d5` | `e7e6` / `e7e5` |
| Short-Sighted (c=1) | `e2e4` / `g1f3` | `d7d5` / `e7e5` | `d7d5` / `d7d5` | `e7e5` / `d7d5` | `d7d5` / `d7d5` |
| Roche | `e2e3` / `e2e3` | `d7d5` / `e7e6` | `e7e6` / `e7e6` | `d7d5` / `e7e6` | `e7e6` / `e7e6` |
