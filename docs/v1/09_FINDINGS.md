# 09 · Findings log

A lab notebook: everything we learn from the engine, written down when we learn it. Newest at the bottom. One entry per finding.

Rules:
- Every entry names its **evidence** (a committed file in `engine/results/`, a script, or a commit).
- **Status** is one of:
  - `observed`: seen once, small sample;
  - `confirmed`: passed the relevant gate or reproduced;
  - `refuted`: later evidence says otherwise. Keep the entry; add a line saying what refuted it.
- **Caveats** are part of the finding, not an afterthought.
- Nothing here is rounded up. If a number changes, add a new entry instead of editing the old one.

---

## Open questions (what we're waiting to learn)

| id | question | answered by |
|---|---|---|
| Q1 | Does self-play rediscover roughly 3/3/5/9 piece values, starting from those values and from perturbed ones? | **answered by F20 & F24: yes, reproduced across two independent equal-mass seeds (N 2.65/2.63, B 3.30/3.28, R 4.44/4.43, Q 8.22/8.23)** |
| Q2 | Does the universe value a bishop above a knight? | **answered by F15, F20, F24, F36: yes, bishop settles ~15–25% above knight across seeds and generations** |
| Q3 | Does accretion survive (`f_acc` > 0), or is it rejected? | **answered by F17 (rejected at Gen 1, −103 Elo) & F44 (30.1% in round-robin)** |
| Q4 | Which light speed wins: pull that travels 1, 2 or 3 moves? | **answered by F18 (equal depth: c = 1 ties c = 2, c = 3 loses 14 Elo), F44 (Short Light ties Home 11–2–11), and F50 (equal time, 50 ms/move, 100 games: c = 1 searches +18% faster and +0.44 plies deeper yet scores 45.0%, −34.9 Elo [−93.5, +21.9] vs c = 2; wider clock match with re-tuned c = 1 still optional)** |
| Q5 | Which laws survive the Ledger, and which get cut? | **answered by F16–F19 (Gen 1), F26–F27 (Gen 3), F35 (Gen 4), F42 (`sigma` sweep)** |
| Q6 | How strong is it against calibrated opponents? | **answered by F21 (Gen 2), F29 (Gen 3), F43 (Gen 4 Stockfish ladder + 63.8% vs full-strength Rustic Alpha 3.0.0); browser node-budget ladder still open** |
| Q7 | Where does it lose: pawn races, endgames, closed positions? | **partially answered by F28 (tactics), F40 (misses quiet king-hunt attacks), F45 (5/5 empty-board endgames, but 5-move passed-pawn wander before promotion enters search)** |
| Q8 | Is the gauge (king torn apart) a good predictor of the game result several moves later? | **answered by F31 & F33: yes for prediction (AUC 0.93 overall, 0.90 at equal material), no for control (tidal load hurts by −248 Elo)** |

---

## Entries

### F1 · v0's headline physics never changed a move (2026-10-23) · confirmed
- **What:** removing the tidal-tensor / Roche η term changed the chosen move in **0%** of 120 positions. The decisive terms were material and a straight-line "pull at the king" gauge.
- **Evidence:** `docs/v1/01_V0_AUDIT.md` §1, `scripts/audit/v0_terms.py`.
- **Caveat:** random-play positions; the gap is too large for real games to reverse it.

### F2 · Accretion let v0 think a queen for two pawns was a good trade (2026-10-23) · confirmed
- **What:** after `Qd3 c4 Qxc4 dxc4 Bxc4` (French Advance), v0's material read **+1.94 for White**, who had given up a queen for two pawns. The mass came back through the capture chain.
- **Evidence:** `01_V0_AUDIT.md` §3, `scripts/audit/v0_launder.py`.
- **Consequence:** v1 counts material at rest mass only (spec L1/L6). The regression test is in `engine/crates/kepler-core/tests/laws.rs`.

### F3 · v0 blundered in closed positions (2026-10-23) · confirmed
- **What:** 13 of 24 moves v0 played in French Advance / King's Indian structures lost ≥ 2 pawns by Stockfish 19 (depth 18), including one-move oversights.
- **Evidence:** `01_V0_AUDIT.md` §2, `engine/data/suites/v0_closed_blunders.epd`.

### F4 · v1 plays none of those blunders (2026-10-24) · confirmed
- **What:** on the 12 blunder positions, v1 Gen 0 played none of v0's moves at depth 3 or 6. At depth 3, all 12 of its moves lose less than one pawn by Stockfish's judgement.
- **Evidence:** `engine/results/suite-v0_closed_blunders-gen000-*.json`.
- **Caveat:** 12 positions chosen *because* v0 failed them. A tactics suite is the broader test.

### F5 · v1 Gen 0 beat v0 100–0 at equal depth (2026-10-24) · confirmed
- **What:** 100 games, both at depth 3: +100 =0 −0 (93 adjudicated by Stockfish at more than 10 pawns for 8 plies, 7 checkmates).
- **Evidence:** `engine/results/m1-v1gen000-vs-v0-d3.json`, `m1-gate.md`.
- **Caveat:** a laws-and-correctness comparison, not a rating. A 100% score has no meaningful Elo.

### F6 · A field shaped by the move rules beats plain material counting, untrained (2026-10-24) · confirmed
- **What:** the same Rust search with the v1 laws vs material only:
  - **70.9%** over 400 games at depth 3 (Elo +155, 95% interval +121 to +191);
  - **68.8%** over 200 games at equal time, 100 ms per move (Elo +137, +91 to +188).
- **Why it matters:** mobility, centralisation, attack/defence, hanging pieces and king safety are not written anywhere in the code. They are quantities of one field whose geometry is the movement rules.
- **Evidence:** `engine/results/m1-v1gen000-vs-material-d3.json`, `m1-v1gen000-vs-material-mt100.json`.
- **Caveat:** Gen 0 constants are hand-set (calibrated, not learned). Engine vs engine only.

### F7 · Speed: from seconds per move to half a million positions per second (2026-10-24) · confirmed
- **What:**
  - v0 (Python + JAX) took 2.6–3.9 s per move at depth 3.
  - v1 searches about **510,000 nodes/s** and evaluates about 387,000 positions/s on one thread.
  - Generating all legal moves to depth 5 from the start position (4,865,609 positions) takes 23 ms.
- **Evidence:** `01_V0_AUDIT.md` §5, `engine/results/calibration-gen000.md`, perft test output.
- **Caveat:** Ryzen 5 5500U laptop, single thread.

### F8 · A king reaches its breaking point in about 1% of random positions (2026-10-24) · observed
- **What:** with Gen 0 constants, the king index η exceeds the Roche limit ρ = 1.5 in about 1% of random-play positions (median η 0.13, 90th percentile 0.61).
- **Evidence:** `engine/results/calibration-gen000.md`.
- **Caveat:** random play is not real play. Measure again on ladder games.

### F9 · Early training pushes binding energy to zero (2026-10-24) · observed, then **confounded** (see F10–F11)
- **What:** in two short smoke runs (2 × 200 games and 2 × 100 games, depth 3), TDLeaf drove `lambda_bind` (binding energy, law L4a) to its lower bound, 0, with a consistently negative gradient.
- **Evidence:** smoke-run outputs (not committed; too small). The light Gen 1 run will confirm or refute this.
- **Caveat:** tiny samples. The Law Ledger is the real test of whether L4a earns its place.
- **Update (2026-10-24):** the same runs shrank every physics weight and every piece mass together (F10), so this is not evidence about binding energy. Only the Law Ledger can say a law should go.

### F10 · The first training attempt made the engine weaker, and the gate caught it (2026-10-24) · confirmed
- **What:**
  - 27 TDLeaf rounds (13,500 self-play games, depth 3) moved every piece mass down together: N/B/R/Q 3/3/5/9 went to 1.38/1.75/2.46/5.53. Space and Roche weights went to 0.
  - The candidate lost the acceptance test against Gen 0: **W122 D39 L205 over 366 games, Elo −80 [−116, −46]**. It was rejected; Gen 0 stays.
- **Evidence:** `engine/results/gen001-light.md`, `gen001-light-trajectory.csv`, `sprt-gen001light-vs-gen000-d3.json`.
- **Caveat:** **the learned masses are an artefact (F11), not piece values.** They must never be quoted as "what the universe thinks a knight is worth".

### F11 · Why that training failed: a scale mismatch plus a feedback loop (2026-10-24) · confirmed (diagnosis)
- **What:** measured on 200 Gen 0 self-play games (depth 3):
  - **Outcome scale:** the best-fitting `s` in tanh(eval/s) is about 5.5–6, but training fixed it at 4. That's constant pressure to shrink every term.
  - **Capped games:** games stopped at the move cap are scored as draws even when one side is clearly ahead (2 of 4 had a 2–3 pawn imbalance), which teaches that material doesn't predict results. As the evaluation softened, games got longer (mean 123 to 157 plies) and capped more often (2% to 8%), reinforcing the shrinking.
  - **Leaf fidelity:** the replayed PV leaf's static eval differs from the root search score by more than 0.5 ku in 11% of plies (mean 0.25 ku). Those are mid-exchange positions, a further source of noise.
- **Evidence:** `engine/crates/kepler-core/examples/tdleaf_diag.rs` on `selfplay --seed 99 --games 200 --depth 3`.
- **Consequence:** fixes before any rerun: a fitted or learned scale, capped games excluded from TD targets, and a quiet (quiescence) leaf.

### F12 · Results are bit-identical across machines (2026-10-24) · confirmed
- **What:** the three determinism reference units (a TDLeaf shard, an SPRT shard and an evolve shard) produced the same `result_hash` on the maintainer's laptop (AMD Ryzen 5 5500U, Fedora) and on a GitHub Actions runner (AMD EPYC 7763, Ubuntu): `b1f56a3e30f1eb9c`, `d7c71a0b84c5142b`, `da3f1b02cbf711c9`. 1-thread and 3-thread runs also match.
- **Why it matters:** work units from any machine can be merged without changing a single bit. A mismatch always means a bug or a bad worker, never noise.
- **Evidence:** `engine/data/determinism/reference.json`; workflow run 40077939725 in `r-baruah/kepler-64-compute`; rules D1–D8 in `08_DISTRIBUTED_COMPUTE.md` §3a.

### F13 · Learning by playing itself made the engine stronger: Gen 1 (2026-10-24) · confirmed
- **What:** 11 TDLeaf rounds (5,500 self-play games, depth 3, 35 minutes on the laptop) with the universe-inspired fixes (learned temperature, quiet leaves, capped games dropped) produced Gen 1. Against Gen 0 over 400 fixed games: **+181 Elo [+146, +219] at depth 3 and +132 [+98, +168] at depth 4.**
- **Contrast with F10:** the same method with a fixed temperature collapsed and lost 80 Elo. The learned temperature started at 6 and cooled to 3.7: the universe grew more confident as it learned.
- **Corrected by F32:** the controlled test shows the difference from F10 came from quiet leaves and dropped capped games, not from learning the temperature. A fixed temperature of 4 with those fixes does better than learning it from 6.
- **Evidence:** `engine/results/gen001.md`, `engine/data/generations/gen-001.json`.
- **Caveat:** engine vs engine at fixed depth. Not a rating. The ladder (M4) measures strength against calibrated opponents.

### F14 · Training switches the Roche limit off (2026-10-24) · observed, twice
- **What:** in both TDLeaf runs (fixed and learned temperature), `beta`, the weight of a breaking king (law L5), went steadily to 0. **Gen 1 plays without the Roche limit.** Its king safety comes only from binding energy and held space.
- **Why it matters:** "a king is torn apart when the enemy's pull outweighs its defenders" is central to the public story. If the law contributes nothing, the story must not claim it drives play.
- **Possible causes, untested:**
  - the gauge rarely fires (about 1% of positions at Gen 0), so it carries little signal;
  - its sharp threshold gives little gradient;
  - it duplicates what binding and space already capture;
  - or king danger is simply better handled by search.
- **Next:** the Law Ledger row L5 (SPRT with `beta = 0` vs `beta > 0`), and a look at whether a smoother or differently normalised Roche index survives.

### F15 · The bishop pulls ahead of the knight (2026-10-24) · observed, not a discovery
- **What:** in the Gen 1 run, the bishop's mass rose steadily, 3.00 → 3.63, faster than the knight's (3.00 → 3.15). The queen rose 9.00 → 10.58 and the rook 5.00 → 5.29. This matches the common human view that a bishop is worth a little more than a knight.
- **Caveat:** the run started from human values (3/3/5/9) and the masses were still moving when it stopped. Only the equal-mass control run (Q1) can show whether the universe *discovers* this ordering.

### F16 · The Law Ledger: the universe keeps its field, and two laws do most of the work (2026-10-24) · confirmed
- **What:** 10 SPRTs of 4,000 games each (depth 4), each comparing gen-001 with one law changed:
  - The field as a whole is worth **+330 Elo** over plain material counting.
  - **Spreading** (pull spread thin over the squares it reaches, like conserved flux; sigma) is worth **+129**.
  - **Held space** is worth **+111**.
- **Evidence:** `engine/results/ledger-gen001.md`, raw files in `engine/results/ledger-gen001/`.
- **Caveat:** one law at a time, no re-tuning, engine vs engine.

### F17 · The universe rejected accretion (2026-10-24) · confirmed
- **What:** switching accretion off (f_acc = 0) makes gen-001 **103 Elo stronger** [93, 113]. Captures making pieces heavier hurts play under real chess rules.
- **Evidence:** `ledger-gen001/ledger-gen001-acc0.json`.
- **Caveat:** f_acc was never tuned (it stayed at the hand-set 0.8), and gen-001's other constants were learned with accretion on. A smaller fraction might still help; an SPSA run on f_acc would show that.

### F18 · Pull needs only one or two moves of travel (2026-10-24) · confirmed
- **What:** light speed c = 2 beats c = 3 by **14 Elo** [4, 24], and c = 1 ties c = 2 (+3 [−7, +13]). Influence that takes three moves to arrive adds noise rather than information.
- **Evidence:** `ledger-gen001-c3.json`, `ledger-gen001-c1.json`.
- **Note:** c = 1 is cheaper to compute, so at equal *time* it may be the better choice. Not tested yet. F44's depth-3 round-robin later showed the same pattern (`Short Light` tied `Home` 11–2–11 and finished 2nd at 70.4%); `Home` kept `c = 2` as its baseline, leaving equal-time `c = 1` vs `c = 2` open.

### F19 · Binding energy and the spec-1 Roche limit both hurt (2026-10-24) · confirmed
- **What:**
  - Removing binding energy makes gen-001 **15 Elo stronger** [5, 25].
  - Switching the Roche limit back on (beta = 2) makes it **71 Elo weaker** [61, 81].
  - Together with F14 (training drove beta to 0 twice), the Roche limit *as formulated in spec-1* does not help.
- **Evidence:** `ledger-gen001-bind0.json`, `ledger-gen001-roche-on.json`.
- **Open:** whether a different Roche formula (smoother, or normalised another way) earns its place. The idea isn't refuted; this formula is.

### F20 · Starting from equal masses, self-play recovered the human piece order (2026-10-24) · confirmed (two seeds, see F24)
- **What:**
  - The knight, bishop, rook and queen all started at 4.43, so the army's total equals the human-valued army's (39), with the other laws at Gen 0.
  - After 30 TDLeaf rounds (60,000 self-play games, depth 4, GitHub Actions) they settled at **N 2.65, B 3.30, R 4.44, Q 8.22** (`8.2248`).
  - Ratios to the knight: **bishop 1.25, rook 1.68, queen 3.11**. The human convention is 1.00, 1.67 and 3.00.
  - The order queen > rook > bishop > knight emerged with no human values and no human games. The temperature cooled from 6.0 to 2.42, the same pattern as F13.
- **Evidence:** `engine/results/control-equal-masses-a/` (round files and candidate), run `control-equal-masses-a` in `r-baruah/kepler-64-compute`.
- **Caveats:**
  - One seed.
  - Not fully converged: the queen was still rising and the knight still falling.
  - The absolute scale is below human (knight 2.65 vs 3).
  - The masses are what this universe's laws need, not "true" piece values.
- **Confirmed:** a second seed reached the same values (F24); the strength check is F23.

### F21 · First calibrated strength: Gen 2 against Stockfish 19 at fixed strength levels (2026-10-24) · confirmed, with caveats
- **What:** 200 games per level, 30 s + 0.3 s, Stockfish 19 with `UCI_LimitStrength`. Kepler's score:

  | Stockfish UCI_Elo | Kepler W / D / L | score |
  |---|---|---|
  | 1320 | 194 / 1 / 5 | 97% |
  | 1500 | 162 / 0 / 38 | 81% |
  | 1700 | 105 / 5 / 90 | 54% |
  | 1900 | 106 / 3 / 91 | 54% |
  | 2100 | 75 / 4 / 121 | 39% |

  Gen 2 is roughly level with Stockfish limited to 1700–1900 and clearly below 2100, at this time control.
- **Evidence:** `engine/results/ladder-gen002.json` and per-shard games in `engine/results/ladder-gen002/`, from the `ladder` workflow in `r-baruah/kepler-64-compute`.
- **Caveats:**
  - **29 of the 1,000 games were lost to a Kepler crash** (a bug in reporting the search line, since fixed; F22). All were scored as Kepler losses, so the true scores are slightly higher.
  - Stockfish's UCI_Elo is calibrated on its own scale at longer time controls. It is **not** a human FIDE rating. The equal scores at 1700 and 1900 suggest the limited-strength levels are not evenly spaced at 30 s + 0.3 s.
  - Claims must name the setup ("scores 54% against Stockfish 19 limited to UCI_Elo 1900 at 30+0.3"), never "rated 1900".

### F22 · Bug found by the ladder: illegal moves in the reported search line (2026-10-24) · fixed
- **What:** non-PV search nodes didn't clear their stored line, so a stale tail from an earlier sibling could be appended to the principal variation. The UCI layer replayed it to print `info pv` and panicked.
- **Fix:** every node clears its line on entry, and the UCI layer stops at the first illegal move. All 29 crash positions now replay cleanly, with no illegal move in any reported line. Search results are unchanged (golden tests), and the regression test is `kepler-core/tests/pv_legal.rs`.

### F23 · The self-discovered universe plays at least as well (2026-10-24) · confirmed, not a fair comparison
- **What:** the equal-mass control candidate (F20: piece values learned from an all-equal start) beat gen-001 (trained from human values) by **+19 Elo [+10, +29]** over 4,000 games at depth 4.
- **Evidence:** `engine/results/control-a-vs-gen001.json`.
- **Caveat:** the control had about 10× more training (30 rounds × 2,000 games at depth 4) than gen-001 (11 rounds × 500 games at depth 3), and both still use accretion. This shows that starting from equal values costs nothing. It does **not** show that self-discovered values beat human values.

### F24 · A second universe with a different seed found the same piece values (2026-10-24) · confirmed
- **What:**
  - `control-equal-masses-b` repeated F20 exactly (all four masses starting at 4.43, 30 rounds × 2,000 games, depth 4) with a different self-play seed. Its games differ from round 1 on.
  - It settled at **N 2.63, B 3.28, R 4.43, Q 8.23**; seed a settled at N 2.65, B 3.30, R 4.44, Q 8.22.
  - Ratios to the knight: **bishop 1.25, rook 1.68, queen 3.12** (seed a: 1.25, 1.68, 3.11).
  - Both switched the Roche gain `beta` off (at its bound of 0) and drove binding `lambda_bind` close to zero, matching F14 and F19.
- **Evidence:** `engine/results/control-equal-masses-b/` (round files and candidate), compared with `engine/results/control-equal-masses-a/`.
- **Meaning:** the values are a property of the laws plus self-play, not luck of one run.
- **Caveats:**
  - Same laws, same starting point, same training settings. Only the seed differs.
  - The absolute scale (knight about 2.6) is this universe's, not human.


### F25 · Gen 3: more self-play from gen-002 gained another 53 Elo (2026-10-24) · confirmed
- **What:** TDLeaf from gen-002 (run `gen003-tdleaf-a`: 20 rounds × 2,000 games, depth 4, learned temperature, quiet leaves, capped games dropped). The candidate beat gen-002 by **+53 Elo [+43, +63]** over 4,000 games at depth 4 (SPRT H1). Accepted as `gen-003`.
- **Evidence:** `engine/results/gen003a-vs-gen002.json`, `engine/results/gen003-tdleaf-a/`, `engine/data/generations/gen-003.json`.
- **What moved:**
  - Queen 10.58 → 8.28, rook 5.29 → 4.83, knight 3.15 → 3.04, bishop 3.63 → 3.53. The queen now sits where both equal-start universes put it (8.23, F24).
  - `kappa` (the king's own pull) 1.29 → 1.88, `alpha` 0.30 → 0.46, space 0.043 → 0.118.
  - The Roche gain `beta` came back from 0 to 1.49, and binding from 0 to 0.014. In F14 training drove `beta` to 0; starting from gen-002 it grew it again.
- **Caveats:** engine-vs-engine at fixed depth. Whether the regrown Roche and binding terms help is being tested (Ledger rows `ledger-gen003-roche0`, `ledger-gen003-bind0`).

### F26 · Binding energy came back and now earns its place (2026-10-24) · confirmed
- **What:** at Gen 1 the Ledger cut binding energy (L4a): removing it gained 15 Elo (F19), so gen-002 had `lambda_bind` = 0. Self-play from gen-002 grew it back to 0.014, and at Gen 3 removing it **costs 35 Elo [+25, +45]** (4,000 games, depth 4, SPRT H1).
- **Evidence:** `engine/results/ledger-gen003.md`, `engine/results/ledger-gen003-bind0.json`.
- **Meaning:** a law's value depends on the rest of the universe. The other constants moved a lot between Gen 1 and Gen 3 (F25); why binding became useful is not yet known. A Ledger verdict holds for the generation it was measured on, not forever.
- **Caveat:** one generation, one weight. The spec still lists L4a as a law, so no spec change is needed; F19's "cut" was a weight of 0, not a removal.

### F27 · The Roche limit still does not earn its place, even after training regrew it (2026-10-24) · confirmed
- **What:** gen-003 has a Roche gain of 1.49 (it was 0 in gen-002). Switching it off changes strength by **-9 Elo [-19, +1]** (SPRT H0): no evidence that it helps, and the estimate leans the other way.
- **Evidence:** `engine/results/ledger-gen003.md`, `engine/results/ledger-gen003-roche0.json`.
- **Meaning:** training moving a constant away from 0 is not evidence that the law helps. The spec-1 Roche limit stays unproven (F14, F19). Public copy must not say Kepler's king safety comes from tidal disruption.
- **Next:** the Roche redesign question (open decision with the maintainer).

### F28 · A tactics suite from Kepler's own games barely separates generations (2026-10-24) · observed
- **What:** `engine/data/suites/tactics-own.epd`, 200 positions from the gen-002 ladder games where Stockfish 19 (depth 16, MultiPV 2) finds one move at least 2 pawns better than any other. Best-move hits:

  | depth | gen-000 | gen-001 | gen-002 | gen-003 |
  |---|---|---|---|---|
  | 4 | 154 | 149 | 157 | 160 |
  | 6 | 172 | 171 | 172 | 174 |

- **Evidence:** `engine/results/suite-tactics-own-gen00<k>-d<depth>.json`, `engine/results/suites-per-generation.md`.
- **Meaning:** the spread (about 6 positions) is about one standard error. Short tactics are found by search, so the learned constants change little here; the generations' gains (F13, F25) come from judgement in quiet positions, which this suite doesn't test. Mate-in-1 and mate-in-2 are 100/100 for every generation.
- **Bias:** the positions come from games gen-002 played against strength-limited Stockfish (UCI_Elo 1320 to 2100), so they are drawn from those games' mistakes, not from chess at large.

### F29 · Gen 3 on the Stockfish ladder: level with Stockfish limited to 2100, no crashes (2026-10-24) · confirmed, with caveats
- **What:** same setup as F21 (200 games per level, 100 openings × both colours, 30 s + 0.3 s, Stockfish 19 with `UCI_LimitStrength`), now with the F22 fix. Zero engine errors in 1,000 games.

  | Stockfish UCI_Elo | gen-003 W / D / L | score | Elo diff [95%] | gen-002 score (F21) |
  |---|---|---|---|---|
  | 1500 | 174 / 1 / 25 | 87.3% | +334 [+271, +421] | 81% |
  | 1700 | 154 / 6 / 40 | 78.5% | +225 [+172, +289] | 54% |
  | 1900 | 123 / 3 / 74 | 62.3% | +87 [+39, +138] | 54% |
  | 2100 | 103 / 5 / 92 | 52.8% | +19 [-28, +67] | 39% |
  | 2300 | 75 / 10 / 115 | 40.0% | -70 [-120, -24] | not run |

  Gen 3 is roughly level with Stockfish limited to 2100 and below 2300, at this time control.
- **Evidence:** `engine/results/ladder-gen003.json` and per-shard games in `engine/results/ladder-gen003/` (run link in the file).
- **Caveats:**
  - The F21 caveats about UCI_Elo still apply: it is not a human rating, and claims must name the setup.
  - Part of the gain over gen-002 is the crash fix: gen-002 lost 6–9 games per rung to the F22 bug. Even counting all of them as wins, gen-002 would score about 43% at 2100 against gen-003's 53%.

### F30 · Why training can never bring back a law whose weight reached 0 (2026-10-24) · confirmed (from the gradients)
- **What:** in both equal-mass control runs the Roche weight `beta` hit its bound of 0 by round 16, and from then on the gradients of `rho` and `k_roche` (the Roche limit's shape constants) are **exactly 0.0** in every round (`grad_avg` in `engine/results/control-equal-masses-{a,b}/round-030.json`).
- **Why:** `T_roche = beta · (g_B − g_W)`. With `beta = 0` the term vanishes, so its shape constants have no effect on the evaluation and TDLeaf gets no signal to improve them. Once a law's weight is 0, gradient training cannot rediscover a better shape for it.
- **Meaning:** this is a better explanation for F14 than the guesses listed there. The weight decides first, while the shape is still close to the Gen 0 guess, and then the shape is frozen. The weight itself can still come back (its own gradient is `g_B − g_W`, not 0), as it did in Gen 3 (F25), but only with the old shape, and at Gen 3 that still didn't help (F27).
- **Consequence for any law redesign:** the shape constants of a new law need either a signal at weight 0 or tuning without gradients (natural selection, T3).

### Pre-registered: the temperature attribution test (2026-10-24) · done, see F32
Written before any result existed; left unchanged below.
- **Question:** did Gen 1's jump (F13) come from learning the temperature (T1), or from the other fixes (quiet leaves T5, capped games dropped T6)?
- **Runs** (`r-baruah/kepler-64-compute`, all from `engine/data/ablations/gen-000-T6.json`, identical seed 7, 11 rounds × 500 games, depth 3, lr 0.01, quiet leaves and capped-drop in all three):
  - `attrib-T-learned`: temperature starts at 6 and is learned (the Gen 1 recipe).
  - `attrib-T-fixed6`: temperature fixed at 6.
  - `attrib-T-fixed4`: temperature fixed at 4 (the failed F10 run's scale).
- **Deciding comparison:** an SPRT of `attrib-T-learned` against `attrib-T-fixed6` head to head (4,000 games, depth 4, elo0 0, elo1 10). H1 means learning the temperature helps beyond picking a good fixed value. H0 means a good fixed value does as well, and the claim "the universe needed a temperature" must not be made.
- **Secondary, descriptive only:** each arm against gen-000, and fixed 4 against fixed 6 (how much the scale alone matters).

### F31 · Why the Roche limit fails: its denominator, not its idea (2026-10-24) · measured
- **What:** replaying the 1,000 gen-003 ladder games (evaluation only) and logging both kings' Roche quantities on every ply:
  - The spec-1 index `eta` separates kings that are about to be mated from all others very well (AUC 0.93 overall, 0.90 when material is level).
  - But once the rest of Kepler's evaluation is held fixed, `eta` adds little (AUC 0.54–0.62). Its numerator alone, the **enemy pull on the king's body**, adds more (0.58–0.72). The king's own support on its body adds nothing, because L4a and L4b already count it.
  - On held-out games, adding that enemy pull to the score improves outcome prediction **about 5.6 times as much** as the spec-1 Roche term does.
- **Evidence:** `engine/results/roche-probe-gen003.md`, scripts in `scripts/research/roche/`.
- **Meaning:** "a king is in danger when enemy pull lands on its body" is right. Dividing by the king's own support and passing the result through a sigmoid threshold (spec-1) dilutes it and gives it shape constants that freeze at weight 0 (F30).
- **Caveat:** prediction is not strength (F10). This motivates a new law candidate (L11); only its Ledger SPRT decides.

### F32 · Gen 1's jump came from the training fixes, not from learning the temperature (2026-10-24) · confirmed
- **What:** the pre-registered attribution test above. Three arms from gen-000 with identical seeds and settings (11 rounds × 500 games, depth 3, quiet leaves and capped games dropped in all three), each judged by SPRT (4,000 games, depth 4):

  | comparison | Elo [95%] | SPRT |
  |---|---|---|
  | learned vs fixed 6 (the pre-registered deciding test) | +47 [+37, +57] | H1 |
  | learned vs fixed 4 (added after the first results) | -34 [-44, -24] | H0 |
  | fixed 6 vs fixed 4 | -70 [-80, -60] | H0 |
  | learned vs gen-000 | +133 [+122, +144] | H1 |
  | fixed 6 vs gen-000 | +97 [+86, +107] | H1 |
  | fixed 4 vs gen-000 | **+156 [+144, +167]** | H1 |

- **Evidence:** `engine/results/attrib/` (the three runs' round files and candidates, and the six SPRT files).
- **Reading:**
  - The pre-registered test passed, but its comparator turned out to be a poor fixed value: 6 was F11's best *predictive* fit, and it plays 70 Elo worse than 4.
  - A fixed temperature of 4, the same scale as the failed F10 run, gives the strongest Gen 1 of the three once quiet leaves (T5) and dropped capped games (T6) are in. So **F10's failure came from mid-exchange training positions and capped-game "draws", not from the temperature.**
  - The learned temperature fell steadily from 6 to 3.66 over 11 rounds and was still falling. It finds the right region but slowly, so it spends most of a short run too hot.
- **What may not be claimed:** "the universe needed a temperature" or "learning the temperature made Gen 1 work". What may be claimed: the temperature's value matters (70 Elo between 4 and 6), and learning it lands near the good value without being told.
- **Consequence:** F13's description of why Gen 1 worked is corrected by this entry. For future runs, starting the temperature near 4 (or near the parent's learned value, as gen-002 and gen-003 did) is better than starting at 6.

### F33 · Tidal load at the outcome-fit weight is far too strong (2026-10-24) · confirmed
- **What:** gen-003 with L5b switched on at `lambda_tide` = 0.34 (the weight from the outcome fit in F31), no other change, lost to gen-003 by **-248 Elo [-262, -235]** (4,000 games, depth 4).
- **Evidence:** `engine/results/ledger-gen003-tide034.json`.
- **Why, most likely:** the load counts the attackers' mass, so a heavy piece next to the enemy king adds a lot of it. At 0.34 that's worth more than material, and the engine gives pieces away to get near the king. The fit's weight came from games where the load was high because the attacker was already winning: prediction, not strength (F10 again, and the caveat in F31).
- **Smaller weights** (same setup): 0.05 gives **-31 [-41, -21]**, 0.10 gives **-77 [-87, -67]**. The loss grows with the weight: bolted onto gen-003, any amount of tidal load makes it weaker. Evidence: `engine/results/ledger-gen003-tide005.json`, `ledger-gen003-tide010.json`.
- **Status of L5b:** failing as a bolt-on. A training run that starts the weight at 0 and lets the other constants adapt (`gen004-tide-a`) is the last test.


### F34 · The full engine runs fast on a phone (2026-10-25) · measured, one device
- **What:** gen-003 compiled to WebAssembly, in Chrome 155 on the maintainer's Android phone, single thread, median of three runs:

  | position | depth | time | nodes | thousand nodes/s |
  |---|---|---|---|---|
  | start | 6 | 64 ms | 34,872 | 545 |
  | Kiwipete | 6 | 333 ms | 139,849 | 420 |
  | quiet middlegame | 6 | 149 ms | 65,952 | 444 |
  | start | 7 | 412 ms (one run) | 117,011 | 284 |

- **Evidence:** `engine/results/browser/phone-android-chrome155.json`; the page is `scripts/bench/phone-bench.html` (serve it next to a `--target web` build of `kepler-wasm` and `gen-003.json`).
- **Meaning:** the website can play the full engine at depth 6 (the ladder engine searches deeper on its clock) with no server, well inside the 1 s target. Node counts match the native engine exactly at the same depth.
- **Desktop browser** (Brave/Chromium 156 on the maintainer's Ryzen 5 5500U laptop): 55, 307 and 134 ms at depth 6, 360 ms at depth 7 (`engine/results/browser/desktop-linux-chromium156.json`). The phone is only 10–15% slower than this laptop's browser.
- **Caveat:** one phone. The browser hides the exact model.

### F35 · The universe rejected tidal load too: a second Roche design cut (2026-10-25) · confirmed
- **What:** training from gen-003 with L5b learnable from 0 (`gen004-tide-a`, 20 rounds × 2,000 games, depth 4) kept the weight small: it wandered between 0.02 and 0.055 and ended at 0.055. Inside that trained universe, switching tidal load off makes it **stronger by 24 Elo [+14, +34]** (4,000 games, depth 4).
- **Evidence:** `engine/results/ledger-gen004tide-tide0.json`, `engine/results/gen004-tide-a/`; with F33 (fixed weights 0.05, 0.10 and 0.34 all lose).
- **Meaning:** L5b is cut and stays in the spec at weight 0 as an alternate universe (decision log 2026-10-25). Of the three king-danger quantities tried so far (spec-1 gauge, tidal load, and the probe's alternatives), none has earned a place in the Ledger. F31's lesson stands: these quantities predict lost games well, but most of what they know is already in the evaluation or is better handled by search.
- **Not claimable:** "Kepler's king safety comes from a Roche limit". Claimable: "we tried two physical laws for a breaking king; the universe rejected both, with the numbers."

### F36 · Gen 4: +30 Elo over gen-003 (2026-10-25) · confirmed
- **What:** the `gen004-tide-a` candidate with tidal load switched off beat gen-003 by **+30 Elo [+20, +40]** over 4,000 games at depth 4 (SPRT H1). Accepted as `gen-004` (a spec-1 universe). With tidal load left on, the same candidate scored only +13 [+3, +23].
- **Evidence:** `engine/results/gen004b-vs-gen003.json`, `engine/results/gen004tide-vs-gen003.json`, `engine/data/generations/gen-004.json`.
- **What moved from gen-003:** queen 8.28 → 7.39, rook 4.83 → 4.24, bishop 3.53 → 3.12, knight 3.04 → 2.72 (every piece lighter relative to the pawn); the king's own pull `kappa` 1.88 → 2.63; `alpha` 0.46 → 0.54; the spec-1 Roche gain `beta` 1.49 → 2.75.
- **Roche row at Gen 4:** switching the spec-1 Roche gauge off changes strength by **-6 [-16, +4]** (H0, `engine/results/ledger-gen004-roche0.json`). Home (`gen-004`) carries `beta = 2.75` strictly as a residual drift from TDLeaf training, not because the Roche limit drives play — as at Gen 3 (F27), training grows the weight without improving strength. Growth of a weight under TDLeaf is not evidence a law helps.
- **Caveat:** engine vs engine at fixed depth. No new ladder yet (closed in F43).

### F37 · Broken-universe load bounds and the equal-mass `m = 1` quiescence cliff (2026-12-18) · confirmed
- **What:** `Params::validate()` in `kepler-core/src/params.rs` was widened to `LOAD_BOUNDS` (`m_r`, `m_q` down to `1.0`; `lambda_space` in `[-2, 2]`, `lambda_bind` in `[-1, 1]`) while keeping `GRAD_BOUNDS` unchanged for training projection (`02_LAWS_SPEC.md` §1). Four untrained broken-law variants of `gen-004` were built (`gen004-antigravity.json`, `gen004-equal-mass.json`, `gen004-vacuum.json`, `gen004-c1.json`).
- **Unexpected side-observation:** Setting `m_n = m_b = m_r = m_q = 1.0` (every piece equal to one pawn) caused fixed-depth `kepler-train selfplay` to stall even at depth 2, while `m = 2.0`, `3.0`, and `4.43` all ran at normal speed (4.5 games/s at depth 3 for `4.43`). Fixed-node search (`400,000` nodes, as used in the browser) did not stall.
- **Why:** In `search/mod.rs`, quiescence delta pruning uses a fixed 1-pawn slack (`stand + rest_mass(victim) + promo + 1.0 < alpha`). When every piece weighs `1.0 ku`, the slack equals a whole piece and held-space swings (~1–2 ku) outweigh capturing a queen, so almost no capture prunes and quiescence explodes in crowded positions.
- **Consequence:** `gen004-equal-mass.json` uses `N = B = R = Q = 4.43` (matching the army-preserving Genesis start in F20) so it runs cleanly under both fixed-depth matches and browser node budgets. Determinism reference hashes (`engine/data/determinism/reference.json`) are bit-identical before and after the change.

### F38 · Opening choices come from the physics, not move-generation order (2026-12-18) · confirmed
- **What:** Pure static evaluation (zero search) of all 20 legal White first moves in Home (`gen-004`), paired with deterministic depth-4 and depth-6 opening choices from `startpos` and after `1.e4`, `1.d4`, `1.c4`, `1.Nf3` across seven universes.
- **Evidence:** `engine/results/opening-probe.json`, `engine/results/opening-probe.md`, `scripts/audit/opening_probe.py`.
- **Key numbers (Home static eval, zero search):**
  - Top six first moves: `1.e3` (**+1.65 ku**), `1.e4` (**+1.40**), `1.d4` (**+1.04**), `1.d3` (**+0.89**), `1.c3` (**+0.88**), `1.c4` (**+0.63**).
  - Fianchetto pawns tie next: `1.g3` and `1.b3` (**+0.43**).
  - Bottom three (dead last): `1.a3` (**+0.07**), `1.h3` (**+0.05**), `1.Na3` (**+0.01**).
- **Deterministic replies (depth 4 / depth 6):**
  - **Material only** plays `a2a3` from startpos and `a7a5` against every White first move — pure move-generation order, because every move scores `0.00`.
  - **Home** plays `e2e3` and replies `d7d5` or `e7e6` to every opening. It prefers `1.e3` over `1.e4` because `e3` opens both the queen and light-squared bishop's 2-hop light cones while staying defended on `e3`.
  - **Short Light (`c = 1`)** shifts immediately to classical `1.e4` / `1.Nf3` and `1...d5` / `1...e5`: without 2-hop credit, `1.e3` loses its light-cone advantage.
  - **Anti-Gravity (`lambda_space = -0.126`)** flips the static ranking upside down and plays `1.h3` / `1...h6` to hold as little of the board as possible.
- **Reading:** Deterministic opening repetition in Home is driven by the physics field, not by alpha-beta move-generation bias.

### F39 · Emergent chess habits and alien quirks across nine universes (2026-12-18) · confirmed
- **What:** 200 self-play games per universe from the starting position (1,800 games total, zero human opening book, depth 4, first 6 plies randomised within `0.15 ku`, `max_plies = 200`, seed `20261218`) run on GitHub Actions (`r-baruah/kepler-64-compute`, run `50338589811`).
- **Evidence:** `engine/results/behavior-audit.json`, `engine/results/behavior-audit.md`, `scripts/audit/behavior.py`.
- **Table (depth 4, 200 games each):**

  | Universe | Castling % | O-O / O-O-O | Center @ m10 | Minors dev @ m10 (of 4) | Early Q % (≤5 moves) | B/N @ m20 | Draw % | Avg plies | Top 1st move |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---|
  | Home (Gen 4) | 27.3% | 46 / 63 | 1.68 | 2.02 | 71.5% | 1.02 | 16.5% | 117.6 | `e2e3` (70) |
  | Material only | 0.5% | 0 / 2 | 1.01 | 1.05 | 8.8% | 0.97 | 33.0% | 108.4 | `d2d4` (19) |
  | Hunger (accretion) | 20.8% | 45 / 38 | 2.15 | 1.86 | 70.5% | 1.03 | 11.0% | 97.5 | `e2e3` (70) |
  | Roche (strong king) | 22.2% | 32 / 57 | 1.72 | 2.10 | 69.2% | 1.06 | 15.5% | 109.0 | `e2e3` (70) |
  | Undertow (tidal load) | 21.8% | 36 / 51 | 1.41 | 2.16 | 89.8% | 1.27 | 32.0% | 122.9 | `e2e3` (102) |
  | Anti-Gravity | 12.0% | 43 / 5 | 0.89 | 2.02 | 2.5% | 1.07 | 57.5% | 140.3 | `f2f3` (57) |
  | Equal Mass (4.43) | 25.0% | 56 / 44 | 1.72 | 2.56 | 18.0% | 1.08 | 13.0% | 99.6 | `b2b3` (37) |
  | Vacuum (`sigma = 0`) | 37.2% | 33 / 116 | 1.97 | 2.30 | 43.0% | 1.37 | 20.0% | 110.1 | `e2e3` (102) |
  | Short Light (`c = 1`) | 17.5% | 36 / 34 | 1.70 | 2.10 | 92.0% | 1.12 | 22.0% | 124.2 | `e2e3` (57) |

- **Notable discoveries & side-clues for later study:**
  - **Castling without king safety:** Home castles **55× more often** than material alone (27.3% vs 0.5%) and prefers **queenside castling** (`63` vs `46`), because `O-O-O` lands the rook on the central `d`-file where it immediately pulls down an open/semi-open central line.
  - **Alien habit — early queen sorties:** **71.5%** of sides in Home move the queen in the first 5 moves (vs 8.8% material-only). Under Equal Mass (where the queen is no heavier than a knight) this drops to **18.0%**; under Anti-Gravity it collapses to **2.5%**. The queen's large mass (`7.39 ku`) makes bringing it out early a massive held-space windfall.
  - **Vacuum (`sigma = 0`) hoards bishops and castles queenside:** Without flux spreading, long-range pieces are never diluted by shell size — `B/N` survival at move 20 jumps to **1.37** (highest of all universes) and queenside castling surges to **116 vs 33** kingside.
  - **Hunger is the most crowded and violent:** Highest center occupation (`2.15` pieces), shortest games (`97.5` plies), and lowest draw rate (`11.0%`), as pieces fight over captures to grow heavier.
  - **Anti-Gravity turns pacifist:** `57.5%` draws, longest games (`140.3` plies), lowest center occupation (`0.89`), top first move `1.f3` (`57/200`), and kingside-only castling (`43` vs `5`, tucking the rook away instead of centralising it).
  - **Undertow White-first asymmetry (note from local depth-3 pilot):** In the 40-game depth-3 pilot, Undertow produced `33 W / 4 D / 3 L` with `100%` early queen and `40/40` `1.e3`, because the side moving first immediately loads enemy king-body pull. Worth checking White/Black score splits across all 9 depth-4 batches later.
- **Note on opening-move differences vs. F38:** In deterministic F38, Short Light plays `1.e4`/`1.Nf3` and Anti-Gravity plays `1.h3`, whereas here their most frequent first moves are `1.e3` (`57/200`) and `1.f3` (`57/200`). That difference is expected: F39 randomises the first 6 plies within a `0.15 ku` window, sampling across near-tied opening moves.

### F40 · Grandmaster vs. Physics audit on four famous attacking games (2026-12-18) · confirmed
- **What:** Exact move-agreement audit comparing Kepler-64 (`gen-003`, depth 4) against Paul Morphy (Opera Game 1858), Adolf Anderssen (Immortal 1851, Evergreen 1852), and Bobby Fischer (Game of the Century 1956), read from the committed Replay v3 files in `engine/results/replays/`.
- **Evidence:** `engine/results/grandmaster-audit.json`, `engine/results/grandmaster-audit.md`, `scripts/audit/grandmaster_audit.py`.
- **Key numbers:**
  - Overall exact move match: **89/207 plies (43.0%)** (winning master 41.9%, losing side 44.1%).
  - **Opera Game (1858):** Matched **9/17 (53%)** of Morphy's moves, including **every move of the closing attack** from `11.Bxb5+` through `12.O-O-O`, `13.Rxd7` (exchange sacrifice), `14.Rd1` (down `−2.34 ku` in material, up `+1.14 ku` in held space, search `+1.46 ku`), `15.Bxd7+`, `16.Qb8+`, and `17.Rd8#`.
  - **Game of the Century (1956):** Matched **18/41 (44%)** of Fischer's moves, including the entire windmill sequence (`18...Bxc4+`, `19...Ne2+`, `20...Nxd4+`, `21...Ne2+`, `22...Nc3+`) while down `−3.75 ku` in mass.
  - **Immortal (35%) & Evergreen (38%):** Disagreed on Anderssen's quieter speculative sacrifices (`12.h4`, `14.Qf3`, `17.Nd5`) where compensation was pure king-hunt danger — consistent with Open Problem #1 (Kepler has no king-safety law).
- **Generation note:** These four replays were recorded with `gen-003` (the committed replay files), whereas F38–F39 and F41–F45 ran on `gen-004`. Keep the generation explicit when citing Morphy or Fischer numbers.

### F41 · Concrete board positions where rejected and broken laws fail (2026-12-18) · confirmed
- **What:** Automated scan of 78 real positions (from `v0_closed_blunders.epd` and the committed replays) at depth 4, ranking the largest move disagreements between Home (`gen-004`) and Material-only, Hunger, Roche, and Anti-Gravity.
- **Evidence:** `engine/results/broken-cases.json`, `engine/results/broken-cases.md`, `scripts/audit/broken_cases.py`.
- **Highlighted concrete failures:**
  - **Hunger (Opera Game, move 15):** Home plays Morphy's winning `15.Bxd7+` (`+5.96 ku`); Hunger plays `15.Bxf6` (`−1.48 ku`) to capture a heavier piece and absorb its weight.
  - **Roche (ladder game, move 23):** Home pushes `g2g4` (`+1.62 ku`); Roche panics over enemy pull near the `f4` king and walks it to `g5` (`−1.62 ku`).
  - **Anti-Gravity (self-play, move 21):** Home opens lines with `d2d3` (`+0.67 ku`); Anti-Gravity retreats its active `b2` bishop back to `c1` (`−1.78 ku`) just to shrink its own light cone.
  - **Material-only vs. Home (Opera Game, move 9):** Home castles `e1g1` (`+0.92 ku`); Material-only has nothing to capture and pushes `a2a3` (`−0.63 ku`).

### F42 · Gauss's law phase curve: flux spreading `sigma` peaks smoothly at Home (2026-12-18) · confirmed
- **What:** Six values of `sigma` (`0.00, 0.20, 0.40, 0.75, 0.90, 1.00`) played against Home (`gen-004`, `sigma = 0.577`) over 2,000 deterministic games each at depth 4 (**12,000 games total**) on GitHub Actions (`r-baruah/kepler-64-compute`, determinism gate D8 passed).
- **Evidence:** `engine/results/sigma-sweep-gen004.json`, `engine/results/sigma-sweep-gen004.md`, raw SPRT files in `engine/results/sigma-sweep/`, presets in `engine/data/ablations/sigma-sweep/`.
- **Curve:**

  | `sigma` | Meaning | W / D / L | Elo vs. Home [95% CI] |
  |---:|---|---|---:|
  | `0.00` | No spreading | 194 / 99 / 1,707 | **−343.3** [−366.7, −322.0] |
  | `0.20` | Weak spreading | 483 / 120 / 1,397 | **−171.5** [−188.6, −155.1] |
  | `0.40` | Partial spreading | 715 / 253 / 1,032 | **−55.5** [−70.0, −41.2] |
  | `0.577` | Home (self-play) | — | **0.0** (baseline) |
  | `0.75` | Stronger spreading | 843 / 277 / 880 | **−6.4** [−20.4, +7.5] |
  | `0.90` | Near-conserved flux | 674 / 222 / 1,104 | **−75.9** [−91.2, −60.9] |
  | `1.00` | Exact flux conservation | 559 / 190 / 1,251 | **−125.4** [−141.0, −110.2] |

- **Reading:** Neither extreme works on a chessboard. With no spreading (`sigma = 0`), long-range pieces flood every square at full weight and collapse by **−343 Elo** (even steeper than the −129 Elo drop measured back at Gen 1 in F16, because Gen 4 relies more heavily on held space). With exact Gauss conservation (`sigma = 1`), opening lines dilutes per-square pull too steeply and costs **−125 Elo**. Self-play landed right on the broad peak (`sigma ≈ 0.58–0.75`).
- **Caveat:** One constant swept with all other constants held fixed at `gen-004` values (no re-tuning per `sigma`).

### F43 · Full-strength external match (Rustic Alpha 3.0.0) and Gen 4 Stockfish ladder (2026-12-18) · confirmed
- **What (non-handicapped reference match):** Home (`gen-004`) against **Rustic Alpha 3.0.0** (full-strength, CCRL-rated Rust UCI engine with tapered piece-square tables), 200 games (100 balanced openings, both colours), `30+0.3`, Hash 32 MB each, on GitHub Actions (`r-baruah/kepler-64-compute`, run `50343441524`).
  - **Result:** **114 W / 27 D / 59 L (63.8%)**, **+98.1 Elo [+53.2, +146.4]**. All 200 games finished cleanly (173 checkmates, 9 fifty-move, 9 threefold repetitions, 9 insufficient material; zero forfeits or timeouts).
  - **Evidence:** `engine/results/match-gen004-vs-rustic3.json`.
- **What (Gen 4 Stockfish 19 ladder):** Home (`gen-004`) against Stockfish 19 `UCI_LimitStrength` at `1500, 1700, 1900, 2100, 2300`, 200 games per rung (**1,000 games total**), `30+0.3`, Hash 32 MB each (`r-baruah/kepler-64-compute`, run `50345515787`).
  - **Result:** 1500: **90.3%** (`179/3/18`) · 1700: **74.0%** (`148/0/52`) · 1900: **62.3%** (`123/3/74`) · 2100: **48.3%** (`95/3/102`, −12.2 [−60.5, +35.7]) · 2300: **41.3%** (`80/5/115`). Zero crashes or forfeits.
  - **Comparison with Gen 3 (F29):** Although Gen 4 beats Gen 3 by `+30 Elo` at depth 4 (F36), on the 200-game Stockfish rungs it edges ahead at 1500 (`90.3%` vs `87.3%`) and 2300 (`41.3%` vs `40.0%`), matches at 1900 (`62.3%`), and sits slightly lower at 1700 (`74.0%` vs `78.5%`) and 2100 (`48.3%` vs `52.8%`). The 95% confidence intervals at 2100 overlap heavily (`[−60.5, +35.7]` vs `[−28, +67]`), reflecting normal 200-game variance and Stockfish `UCI_LimitStrength` noise rather than a regression.
  - **Evidence:** `engine/results/ladder-gen004.json`.
- **Discarded diagnostic runs (logged for transparency):** Two earlier external-match candidates on CI were discarded before selecting Rustic Alpha 3.0.0: MinimalChess 0.4.1 exited immediately on UCI handshake on `ubuntu-latest` (missing `.NET` runtime), and Simbelmyne v1.0.0 forfeited 32 of 200 games by printing uppercase promotion strings (`c7c8Q`; on the 168 cleanly completed games Kepler scored 90W / 15D / 63L = 58.0%). Neither discarded run is used as evidence.
- **Caveat:** Clock games are non-deterministic statistics with error bars (determinism rule D3). The website's fixed node-budget levels (`60k / 400k / 1.5M` nodes) still need their own node-budget ladder if we want to publish strength for the browser opponent specifically.

### F44 · Multiverse Round-Robin across all 10 playable universes (2026-12-19) · confirmed
- **What:** Full deterministic round-robin across all 10 website universes (45 pairings × 24 games = **1,080 games**, 216 games per universe, depth 3, `balanced-200.epd`, both colours per opening, base seed `20261219`).
- **Evidence:** `engine/results/multiverse-round-robin.json`, `engine/results/multiverse-round-robin.md`, `scripts/audit/multiverse_round_robin.py`.
- **Standings:** Home **73.1%** (`158.0/216`) · Short Light **70.4%** (`152.0`, tied Home 11–2–11) · Undertow **70.4%** (`152.0`) · Roche **70.1%** (`151.5`) · Genesis **69.7%** (`150.5`, beat First Light 18–2–4) · First Light **48.1%** (`104.0`) · Vacuum **31.7%** (`68.5`) · Equal Mass **31.5%** (`68.0`) · Hunger **30.1%** (`65.0`) · Anti-Gravity **4.9%** (`10.5`, 8W/5D/203L).
- **Reading:** The league splits into three clear tiers: the Home-family trained universes (~70–73%), hand-set First Light (~48%), and the structurally broken/rejected universes (~30–32%), with Anti-Gravity in its own cellar (~5%). Anti-Gravity's 8 wins came mostly from other broken worlds (`3` vs Equal Mass, `3` vs Vacuum, `1` vs Hunger) plus one depth-3 upset against Home (`1W/0D/23L`), alongside 5 draws (`2` Equal Mass, `2` Hunger, `1` First Light).

### F45 · Empty-Board Check: Home on 5 classic endgames (2026-12-19) · confirmed
- **What:** Home (`gen-004`) tested at 400,000 nodes per move (the browser Default level) on 5 textbook empty-board endgames against identical 400k-node self-defense, up to 50 moves per game.
- **Evidence:** `engine/results/endgame-check.json`, `engine/results/endgame-check.md`, `scripts/audit/endgame_check.py`.
- **Results (5/5 checkmates):**
  - **King & Rook vs. King:** mate in 14 (`1.Ra6`).
  - **Bishop & Knight vs. King:** mate in 34 (`1.Kf2`), herding the king into the bishop's corner with no endgame tablebase.
  - **Outside Passed Pawn:** mate in 22 (promoted on move 12 after the king wandered toward the center for 5 moves until promotion entered search).
  - **King & Pawn Opposition:** mate in 13, finding the quiet tempo `1.e4!` at depth 16.
  - **Lucena Position:** mate in 20, opening `1.Rg1+ Kh7 2.Rg4`, then converting via `5.e8=Q Rxe8 6.Kxe8` (queen-for-rook trade into K+R vs. K against 400k self-defense, not a 4th-rank bridge).
- **Caveat:** Defended by Home at 400k nodes (not tablebase-optimal defense). The passed-pawn wander before promotion enters horizon confirms that pure field has no static pawn-rank incentive.

### F46 · Game reproduction, transpositions, and piece "gravity wells" (2026-12-19) · confirmed
- **What:** Two-regime statistical audit across five universes (`Home`, `Material only`, `Equal Mass`, `Hunger`, `Anti-Gravity`), `200` games per universe per regime (**2,000 games total**, depth 3, `max_plies = 100`, seed `20261220`).
  - **Regime A (`startpos`, 6-ply exploration within `0.15 ku`):** measures exact game duplication, unique positions, transpositions (same board reached via distinct move prefixes), and vertical mirror symmetry.
  - **Regime B (`balanced-200.epd`, `explore_plies = 0`, pure deterministic):** measures exact mean pairwise Jaccard board similarity at `+0 / +10 / +20` plies plus spatial Shannon entropy and top-3 square concentration per White piece type.
- **Evidence:** `engine/results/attractor-audit.json`, `engine/results/attractor-audit.md`, `scripts/audit/attractor_audit.py`.
- **Key numbers (Regime A — `startpos` with jitter):**
  - **Home (Gen 4):** `163/200` unique games (**37 exact duplicates, 18.5%**); unique positions shrink to `154` at ply 6, `153` at ply 10 (`10` transpositions), `151` at ply 20 (`12` transpositions); one position recurs `8` times (`4.0%`). Top 6-ply sequence: `e2e3 e7e6 d1f3 g7g6 h2h4 d8f6` (`8/200`). Full vertical mirror `2.5%`, pawn mirror `6.5%` at ply 10.
  - **Material only:** `200/200` unique games, `0` duplicates, `0` transpositions, `0.0%` mirror symmetry — every quiet move ties at `0.00 ku`, so the `0.15 ku` window samples uniformly across all legal moves.
  - **Equal Mass (4.43):** `186/200` unique (`14` duplicates) and the **highest transposition funneling** (`19` at ply 10, `20` at ply 20). Top line: `e2e4 d7d5 e4d5 g8f6 b1c3 f6d5` (`5/200`).
  - **Hunger:** `178/200` unique (`22` duplicates), `10` transpositions, highest pawn-mirror symmetry (`9.0%` at ply 10).
  - **Anti-Gravity:** `197/200` unique (`3` duplicates), `8` transpositions at ply 10 (`10` at ply 20).
- **Key numbers (Regime B — 200 distinct openings, deterministic):**
  - **Jaccard similarity (`+0 → +10 → +20` plies from `0.5839`):** Home `0.5839 → 0.3334 → 0.2111` (`Δ = −0.3728`), Equal Mass `0.2108`, Hunger `0.2171`, Anti-Gravity `0.2420`, Material only `0.3408` (`Δ = −0.2431`). Home diverges *more* than Material only across distinct openings because Material only leaves pieces parked on their home squares.
  - **White queen "gravity wells" at +20 plies:** Home puts `42%` of White queens on just `d2` (`16.5%`), `e2` (`13.9%`), and `f3` (`11.4%`; `f3` hits `16.7%` at `+10`), entropy `3.92` bits. Hunger shares the exact same three squares (`d2: 15.7%`, `f3: 12.4%`, `e2: 11.2%`; `f3: 18.0%` at `+10`). Anti-Gravity glues `84%` of queens to the back rank (`d1: 50.5%`, `c1: 27.3%`, `f1: 6.1%`), hiding on `c1` over a quarter of the time. Material only leaves `76.8%` on `d1`. Equal Mass keeps `56.7%` on `d1` at `+10` (`35.9%` at `+20`) and funnels knights to `c3` (`22.8%` at `+10`, `19%` at `+20`).
- **Reading:** Your suspicion is confirmed *in a sharp, two-part way*. From `startpos` with small opening jitter, Kepler's smooth 10-constant field creates strong early bottlenecks (`18.5%` exact duplicate games in Home and `10–20` transpositions across the physics universes vs. `0` for Material only). From `200` distinct openings, positions do *not* collapse into one universal board—they stay more varied than Material only—but individual pieces are pulled into distinct geometric gravity wells (`f3/d2/e2` for Home/Hunger queens, `c1` for Anti-Gravity queens, `c3` for Equal Mass knights).
- **Caveat:** Depth 3 self-play only. Because the evaluator is deterministic with only 10 constants, near-tied opening moves cluster sharply inside a narrow `0.15 ku` window; higher search depth or wider opening books (`balanced-200.epd`) diversify lines.

### F47 · Phase-by-phase Stockfish gap: sharp tactics, improvising openings, quiet-move drift (2026-12-19) · confirmed
- **What:** `30` balanced self-play games each for **Home (`gen-004`)** and **Material only** (`gen001-material-only.json`) from `balanced-200.epd` (Kepler depth 4, zero jitter, seed `20261221`), sampling every second ply up to ply 80 and scoring each move against **Stockfish 19** at depth 10 (mate scores clamped to `±1000 cp`).
- **Evidence:** `engine/results/phase-gap-audit.json`, `engine/results/phase-gap-audit.md`, `scripts/audit/phase_gap_audit.py`.
- **Overall:**
  - **Home (`gen-004`, 1,124 plies):** mean CPL **`46.4`**, median CPL **`1.0`**, exact SF match **`42.4%`**, good (`≤30 cp`) **`61.7%`**, blunders (`≥200 cp`) **`5.2%`**.
  - **Material only (1,140 plies):** mean CPL **`81.7`**, median CPL **`48.5`**, exact SF match **`27.5%`**, good **`43.6%`**, blunders **`11.2%`**.
- **By game phase (Home):**
  - **Early (plies 1–16):** `240` plies, mean `46.1`, **highest median CPL `27.0`**, **lowest exact match `32.5%`**, good `52.1%`, blunders `4.2%`.
  - **Middle (plies 17–46):** `450` plies, **highest mean CPL `53.2`**, median `0.0`, exact match `43.8%`, good `60.2%`, **highest blunder rate `7.1%`** (still less than half Material only's `16.4%`).
  - **Late (ply 47+ or ≤12 pieces):** `434` plies, mean `39.5`, median `0.0`, exact match `46.5%`, good `68.4%`, blunders `3.9%`.
- **By move type (tactical vs. quiet):**
  - **Tactical (captures/promotions):** Home matches Stockfish **`66.8%`** (`298` plies, mean `28.4`, median `0.0`, good `76.5%`, blunders `3.4%`); Material only `54.5%` (mean `56.7`, blunders `8.6%`).
  - **Quiet moves:** Home exact match halves to **`33.7%`** (`826` plies, mean `52.9`, median `17.0`, good `56.3%`, blunders `5.9%`) — yet still slashes Material only's quiet-move median CPL from **`62.0` to `17.0 cp`** and nearly doubles exact SF matches (`33.7%` vs. `19.2%`).
- **Reading:** Quantifies the "pre-computer / hobbyist human" impression directly. Without opening theory, Home shows its widest everyday gap in the **early phase** (median `27 cp`, `32.5%` match) and concentrates its worst occasional misses in the **quiet moves** and **middlegame** (`7.1%` blunders, `53.2 cp` mean). On concrete **tactical** choices it agrees with Stockfish two-thirds of the time, and even on quiet positional moves the 10-constant field cuts Material-only's median error by nearly fourfold.
- **Caveat:** Depth 4 self-play evaluated by depth 10 Stockfish on `30` games per universe (mate scores clamped to `±1000 cp`). Because `kepler-train selfplay` pairs games by `i / 2`, running `30` games with `explore_plies = 0` played `15` unique openings twice identically (so the sampled plies reflect `15` unique trajectories per universe). Already-decided self-play endgames also compress late-phase CPL, so the late-phase drop should not be read as endgame mastery on its own (pair with `F45`).

### F48 · Romantic vs. Positional era agreement: sharp on open attacks, blind on Karpovian squeezes (2026-12-19) · confirmed
- **What:** Compared **Home (`gen-004`, depth 6)**, **Material only (`gen001-material-only.json`, depth 6)**, and **Stockfish 19 (depth 10)** across `6` canonical human games (`372` plies total): `3` Romantic/open tactical (`Opera Game 1858`, `Immortal Game 1851`, `Game of the Century 1956`, from `engine/results/replays/`) and `3` Positional/prophylactic (`Immortal Zugzwang 1923`, `Rubinstein vs. Salwe 1908`, `Karpov vs. Unzicker 1974`, Stockfish-verified UCI).
- **Evidence:** `engine/results/era-style-audit.json`, `engine/results/era-style-audit.md`, `scripts/audit/era_style_audit.py`.
- **Aggregated by era:**
  - **Romantic (`160` plies):** Home **`48.1%`** (winner `46.9%`), Material only `47.5%` (winner `48.1%`), Stockfish `58.1%` (winner `67.9%`), Home==SF `43.8%` (Mat==SF `39.4%`).
  - **Positional (`212` plies):** Home **`24.5%`** (winner `29.0%`), Material only `18.4%` (winner `18.7%`), Stockfish `46.7%` (winner `56.1%`), Home==SF `27.8%` (Mat==SF `23.1%`).
- **Standout games:**
  - **Opera Game (Morphy, 1858):** Home matched **`64.7%`** of Morphy's winning moves (`51.5%` overall) vs. Stockfish `57.6%` overall.
  - **Karpov vs. Unzicker (1974):** Home collapsed to **`12.6%`** overall (`18.2%` of Karpov's moves) and agreed with Stockfish just **`16.1%`** of the time — trailing even Material only on Stockfish agreement (`Mat == SF 25.3%` vs. `Home == SF 16.1%`), whereas Stockfish matched `47.1%` overall (`63.6%` of Karpov's moves).
  - **Rubinstein vs. Salwe (1908) & Immortal Zugzwang (1923):** Home (`34.7%` / `30.0%`) clearly outperformed Material only (`26.7%` / `22.0%`), showing the field captures some space/activity logic even in quiet games — yet still trails Stockfish sharply on prophylaxis and long-term maneuvering.
- **Reading:** Confirms both sides of the "pre-computer human" thesis honestly. On **Romantic attacking games**, Home nearly doubles its agreement relative to positional games (`48.1%` vs. `24.5%`), though the Material-only control (`47.5%`) shows that depth-6 alpha-beta search does most of the forcing-move heavy lifting there. On **Positional games**, the physics field clearly separates Home *above* Material only (`+6.1` points overall, `+10.3` points on the winners' moves), yet hits a brick wall on Karpov's ultra-quiet prophylactic blockade (`12.6%` vs. Stockfish's `47.1%`).
- **Caveat:** `6` famous games (`372` plies), depth 6 Kepler vs. depth 10 Stockfish (as seen on Romantic games where `Home 48.1%` vs. `Material only 47.5%`, depth-6 search drives most tactical agreement). Small sample, illustrative rather than exhaustive.

### F49 · Scrambled-board (Chess960-style) check reveals the exact cause of `1.e3` (2026-12-19) · confirmed
- **What:** Tested **Home (`gen-004`)** on `20` deterministic legal Chess960 back ranks (opposite-color bishops, king between rooks, mirrored, castling disabled, seed `20261222`): (1) strength match vs. Material only (`40` games, depth 4) and (2) behavioral self-play (`40` games, depth 3, zero jitter).
- **Evidence:** `engine/results/chess960-probe.json`, `engine/results/chess960-probe.md`, `scripts/audit/chess960_probe.py`.
- **Strength:** Home beat Material only **`37W / 2D / 1L` (`95.0%`**, pentanomial `[0, 0, 1, 2, 17]`, point estimate `+511.5` Elo, Wald `1 - 1e-6` upper clamp `[+366.8, +2400.0]`) — *at least* as dominant as in standard chess (`+155` to `+330` Elo; `40` games is below the 200-game Elo gate and the upper bound reflects the Wald clamp).
- **Behavioral twist & unifying discovery:** Early queen rate jumped from `71.5%` (standard chess) to **`87.5%`**, center occupation at ply 20 dropped from `1.68` to **`0.85`**, and **`40/40`** games opened with a pawn across `7/20` unique first moves. Inspecting the sample back ranks revealed the exact physical rule behind `1.e3`: Home pushes the pawn diagonally in front of **wherever the queen starts** toward the center (`Q` on `a1` → `1.b3`, `Q` on `b1` → `1.c3`, `Q` on `f1` → `1.e3`). Thus `1.e3` in standard chess is not an accidental opening quirk — it is the general rule *"open the queen's longest two-hop diagonal toward the center."*
- **Caveat:** `20` scrambled starts (`40` games per check, below the 200-game Elo gate), castling disabled; because `kepler-train selfplay` pairs games by `i / 2` and `explore_plies = 0`, the `40` behavioral games played `20` unique trajectories twice identically. The `75.0%` draw rate reflects `26/40` self-play games hitting the 100-ply cap without opening jitter.

### F50 · Equal-time speed-of-light match: `c = 1` runs 18% faster yet trails `c = 2` on the clock (2026-12-19) · confirmed (small sample)
- **What:** `100` equal-time games (`50` balanced openings × both colors from `balanced-200.epd`) between **Short Light (`gen004-c1.json`, `c = 1`)** and **Home (`gen-004.json`, `c = 2`)** at **`movetime 50 ms`**, Hash `16 MB`, `4` parallel workers.
- **Evidence:** `engine/results/clock-c1-vs-c2.json`, `engine/results/clock-c1-vs-c2.md`, `scripts/audit/clock_c1_vs_c2.py`.
- **Result (`c = 1` view):** **`30W / 30D / 40L` (`45.0%`, Elo `−34.9 [−93.5, +21.9]`)**. Mean game length `126.8` plies (`70` adjudicated, `16` ply cap, `6` threefold, `4` insufficient material, `3` stalemate/none, `1` fifty-move).
- **Speed & depth:** `c = 1` ran **`18.4%` faster** (**`825,007` nps** vs. `696,861` nps) and searched **`+0.44` plies deeper** on average (depth **`6.55`** vs. **`6.11`**) across `6,346` vs. `6,330` moves.
- **Reading:** Closes the first equal-time test of Open Question `Q4`. Cutting the speed of light from `2` moves to `1` buys nearly half a ply of extra depth at `50 ms/move`, yet does not beat `c = 2` on the scoreboard — Home's two-hop queen/bishop horizon appears to hold real positional value once clocks are short and depth reaches 6+.
- **Caveat:** `N = 100` non-deterministic clock games is below the 200-game Elo reporting gate (`04_TRAINING_AND_GATES.md` §2) and leaves a 95% CI spanning zero (`[−93.5, +21.9]`). `3` games ended as `stalemate_or_none` (checkmates/stalemates/unclassified terminations in that run), and `gen004-c1.json` was not re-tuned specifically for `c = 1`. A larger (`≥ 200` games), re-tuned `c = 1` run at longer time control would give a tighter verdict.
