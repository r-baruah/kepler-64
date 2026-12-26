# Scrambled-Board (Chess960-style) Physics Probe

Tests **Home (Gen 4)** on `100` deterministic legal Chess960 back ranks (seed `20261222`, castling disabled).

## Strength: Home (Gen 4) vs. Material only (depth 4, 200 games)

- **Result:** `179W / 9D / 12L` (**91.8%**, pentanomial `[0, 1, 11, 8, 80]`)
- **Elo estimate (pentanomial Wilson 95% CI):** **`+418.5`** `[+339.5, +497.4]`

## Behavioral adaptation: Home self-play (depth 3, 100 unique games, zero jitter)

- **Early queen rate (≤5 moves):** **76.0%** (standard Chess Home: `71.5%`)
- **Center occupation at ply 20:** **1.26** pieces (standard Chess Home: `1.68`)
- **First-move diversity:** **12 / 100** distinct opening moves (`100/100` games opened with a pawn)
- **Mean plies:** `91.9` · **Draws:** `72.0%` · **Checkmates:** `4.0%`

### Sample scrambled starts & Home's deterministic first move

| Back rank | 1st move |
|---|---|
| `QBRNBKRN` | `b2b3` |
| `RQKRNBBN` | `c2c3` |
| `BRNBNQKR` | `e2e3` |
| `BNRBQKNR` | `e2e3` |
| `QNRBBKRN` | `b2b3` |
| `BRNQNBKR` | `e2e3` |
| `QBBRNKRN` | `b2b3` |
| `QNRBKRBN` | `b2b3` |

Total elapsed: 72.0s (`scripts/audit/chess960_probe.py`).
