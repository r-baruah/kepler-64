# Grandmaster vs. Physics Audit

How often Kepler-64 (`gen-003`, depth 4, zero chess heuristics) picks the exact same move as Paul Morphy, Adolf Anderssen, and 13-year-old Bobby Fischer in four famous attacking games (`engine/results/replays/`).

- **Overall exact match:** 89/207 plies (43.0%)
- **Winning master's moves:** 44/105 (41.9%)
- **Losing side's moves:** 45/102 (44.1%)

| Game | Winner | Winner match | Loser match | Peak winner held space | First mate seen |
|---|---|---:|---:|---:|---|
| Opera Game (1858) | Paul Morphy | 9/17 (53%) | 7/16 (44%) | +2.14 ku at 13.Rxd7 (mat +2.5) | 16.Qb8+ (M2) |
| Immortal Game (1851) | Adolf Anderssen | 8/23 (35%) | 11/22 (50%) | +1.41 ku at 1.e4 (mat +0.0) | 21.Nxg7+ (M3) |
| Evergreen Game (1852) | Adolf Anderssen | 9/24 (38%) | 9/23 (39%) | +1.41 ku at 1.e4 (mat +0.0) | 21.Qxd7+ (M4) |
| Game of the Century (1956) | Robert James Fischer | 18/41 (44%) | 18/41 (44%) | +2.36 ku at 28...Rxe1 (mat +11.5) | 37.Ke1 (M4) |

## Opera Game (1858)
- Matched moves: 3.d4, 5...dxe5, 7.Qb3, 9...b5, 10...cxb5, 11.Bxb5+, 11...Nbd7, 12.O-O-O, 12...Rd8, 13.Rxd7, 13...Rxd7, 14.Rd1, 15.Bxd7+, 16.Qb8+, 16...Nxb8, 17.Rd8#
- Moments where the winner was down >= 2 ku in mass:
  - `14.Rd1`: mat -2.34 ku, held space +1.14 ku, search +1.46 ku (MATCH)
  - `17.Rd8#`: mat -9.32 ku, held space -1.96 ku, search +29999.00 ku (MATCH)

## Immortal Game (1851)
- Matched moves: 2...exf4, 3...Qh4+, 4.Kf1, 5.Bxb5, 9.Nf5, 11...cxb5, 12...Qg6, 13.h5, 13...Qg5, 14...Ng8, 15.Bxf4, 15...Qf6, 17...Qxb2, 19...Qxa1+, 21.Nxg7+, 21...Kd8, 22.Qf6+, 22...Nxf6, 23.Be7#
- Moments where the winner was down >= 2 ku in mass:
  - `12.h4`: mat -3.53 ku, held space +0.11 ku, search -2.44 ku (Kepler preferred `d1f3`)
  - `13.h5`: mat -3.53 ku, held space -0.01 ku, search -2.60 ku (MATCH)
  - `14.Qf3`: mat -3.53 ku, held space +0.16 ku, search -3.44 ku (Kepler preferred `d1d2`)
  - `15.Bxf4`: mat -2.53 ku, held space -0.00 ku, search -1.23 ku (MATCH)
  - `16.Nc3`: mat -2.53 ku, held space -0.19 ku, search -1.74 ku (Kepler preferred `e4e5`)
  - `17.Nd5`: mat -2.53 ku, held space -0.20 ku, search -0.70 ku (Kepler preferred `d3d4`)

## Evergreen Game (1852)
- Matched moves: 4...Bxb4, 5.c3, 6.d4, 8...Qf6, 10...Nge7, 13.Qa4, 16.Bxd3, 17...gxf6, 18.exf6, 18...Rg8, 19...Qxf3, 21.Qxd7+, 21...Kxd7, 22.Bf5+, 22...Ke8, 23.Bd7+, 23...Kf8, 24.Bxe7#
- Moments where the winner was down >= 2 ku in mass:
  - `7.O-O`: mat -2.00 ku, held space +0.33 ku, search -0.95 ku (Kepler preferred `f3d4`)
  - `8.Qb3`: mat -2.00 ku, held space +0.87 ku, search -0.27 ku (Kepler preferred `f3g5`)
  - `9.e5`: mat -2.00 ku, held space +0.31 ku, search -0.45 ku (Kepler preferred `f1d1`)
  - `10.Re1`: mat -2.00 ku, held space +0.48 ku, search -0.70 ku (Kepler preferred `f1d1`)
  - `11.Ba3`: mat -2.00 ku, held space +0.26 ku, search -0.99 ku (Kepler preferred `f3g5`)
  - `18.exf6`: mat -2.04 ku, held space +0.63 ku, search -1.06 ku (MATCH)

## Game of the Century (1956)
- Matched moves: 4.d4, 7.Qxc4, 10.Qc5, 12...Nxc3, 13.bxc3, 14.Bxe7, 16...Rfe8+, 17.Kf1, 18...Bxc4+, 19.Kg1, 19...Ne2+, 20.Kf1, 20...Nxd4+, 21.Kg1, 21...Ne2+, 22.Kf1, 22...Nc3+, 23.Kg1, 23...axb6, 24.Qb4, 24...Ra4, 25...Nxd1, 26...Rxa2, 27...Nxf2, 28...Rxe1, 29...Bf8, 30.Nxe1, 30...Bd5, 37.Ke1, 38.Kd1, 38...Bb3+, 39.Kc1, 39...Ne2+, 40.Kb1, 40...Nc3+, 41.Kc1
- Moments where the winner was down >= 2 ku in mass:
  - `18...Bxc4+`: mat -3.75 ku, held space -0.58 ku, search +1.43 ku (MATCH)
  - `19...Ne2+`: mat -3.75 ku, held space -0.69 ku, search +1.93 ku (MATCH)
  - `20...Nxd4+`: mat -2.75 ku, held space -0.65 ku, search +1.90 ku (MATCH)
  - `21...Ne2+`: mat -2.75 ku, held space -0.93 ku, search +2.89 ku (MATCH)
  - `22...Nc3+`: mat -2.75 ku, held space -0.93 ku, search +2.89 ku (MATCH)
