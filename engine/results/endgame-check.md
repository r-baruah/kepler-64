# The Empty-Board Check (Endgame Flip Side)

Home (Gen 4) tested on 5 classic endgames at **400,000 nodes per move** (the browser Default level), playing both sides up to 50 moves. Passed **5/5**.

| Endgame | Verdict | Outcome | Moves | 1st move | Line |
|---|---|---|---:|---|---|
| **King & Rook vs. King** | Solved | 1-0 (checkmate) | 14 | `a2a6` | `a2a6 e5d5 e1d2 d5d4 a6a5 d4e4 d2c3 e4e3` |
| **Bishop & Knight vs. King** | Solved | 1-0 (checkmate) | 34 | `e1f2` | `e1f2 e5e4 d2f4 e4d5 f2e3 d5e6 e2d4 e6d5` |
| **Outside Passed Pawn** | Solved | 1-0 (checkmate) | 22 | `e1e2` | `e1e2 b4c4 e2f3 c4c5 f3e4 c5d6 e4f5 d6e7` |
| **King & Pawn Opposition** | Solved | 1-0 (checkmate) | 13 | `e3e4` | `e3e4 e7f7 e5d6 f7e8 e4e5 e8f7 e5e6 f7f6` |
| **Lucena Position** | Solved | 1-0 (checkmate) | 20 | `f1g1` | `f1g1 g7h7 g1g4 d2e2 g4d4 h7g6 e8d7 g6f5` |

Generated in 22.9s (`scripts/audit/endgame_check.py`).
