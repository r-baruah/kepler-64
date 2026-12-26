# Equal-Time Speed-of-Light Match: `c = 1` vs. `c = 2`

Plays `100` equal-time games (`50` openings × both colors from `balanced-200.epd`) at **`movetime 50 ms`**, Hash `16 MB`, `4` parallel workers. Score is from **Short Light (`c = 1`)**'s point of view against **Home (`c = 2`)**.

## Result

- **W / D / L (`c = 1` view):** `30 / 30 / 40` (**45.0%**)
- **Elo diff (`c = 1` minus `c = 2`):** **`-34.9`** `[-93.5, +21.9]`
- **Mean game length:** `126.8` plies
- **Terminations:** adjudicated: 70, fifty_move: 1, insufficient_material: 4, ply_cap: 16, stalemate_or_none: 3, threefold: 6

## Speed & search depth comparison

| Universe | Light speed | Mean depth | Mean nodes/s | Moves measured |
|---|---:|---:|---:|---:|
| Short Light | `c = 1` | `6.55` | `825,007` | `6346` |
| Home (Gen 4) | `c = 2` | `6.11` | `696,861` | `6330` |

Total elapsed: 172.3s (`scripts/audit/clock_c1_vs_c2.py`).
