# Attractor & Game-Reproduction Audit

Tests game duplication, transposition funneling, mirror symmetry, piece spatial entropy, and pairwise board similarity across 5 universes (200 games/universe/regime, depth 3, max_plies 100, seed `20261220`).

## Regime A — `startpos` with small opening jitter (`explore_plies=6`, `0.15 ku`)

| Universe | Unique games | Dups | Uniq @p6 | Uniq @p10 | Uniq @p16 | Uniq @p20 | Transp @p10 | Transp @p20 | Top @p10 | Full mirror @p10 | Pawn mirror @p10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Home (Gen 4) | 163/200 | 37 | 154 | 153 | 151 | 151 | 10 | 12 | 8 (4.0%) | 2.5% | 6.5% |
| Material only | 200/200 | 0 | 200 | 200 | 200 | 200 | 0 | 0 | 1 (0.5%) | 0.0% | 0.0% |
| Equal Mass (4.43) | 186/200 | 14 | 176 | 167 | 166 | 166 | 19 | 20 | 5 (2.5%) | 2.0% | 7.0% |
| Hunger (accretion) | 178/200 | 22 | 173 | 164 | 164 | 164 | 10 | 10 | 5 (2.5%) | 3.0% | 9.0% |
| Anti-Gravity | 197/200 | 3 | 195 | 188 | 186 | 186 | 8 | 10 | 3 (1.5%) | 2.0% | 3.5% |

### Most-repeated 6-ply openings (Regime A)

- **Home (Gen 4):** `e2e3 e7e6 d1f3 g7g6 h2h4 d8f6` (8/200) · `e2e3 e7e6 d1e2 b7b6 e2f3 b8c6` (7/200) · `e2e3 e7e6 d1f3 d8e7 b2b3 e7f6` (4/200)
- **Material only:** `g1f3 b7b6 f3g1 g8h6 h2h4 c8a6` (1/200) · `g1f3 b7b5 h2h3 a7a5 d2d4 b8a6` (1/200) · `h2h3 g8f6 h3h4 e7e5 g2g3 b8a6` (1/200)
- **Equal Mass (4.43):** `e2e4 d7d5 e4d5 g8f6 b1c3 f6d5` (5/200) · `e2e4 d7d5 e4d5 g8f6 d2d4 d8d5` (3/200) · `e2e3 b7b6 d1f3 b8c6 f1b5 c8b7` (2/200)
- **Hunger (accretion):** `e2e3 e7e6 d1f3 d8f6 b1c3 h7h5` (5/200) · `e2e4 d7d5 b1c3 d5d4 c3a4 e7e6` (3/200) · `d2d4 b7b6 e2e3 e7e6 d1f3 b8c6` (3/200)
- **Anti-Gravity:** `f2f3 e7e6 a2a3 b8a6 b1c3 g8e7` (2/200) · `e2e3 e7e5 b1a3 f8a3 b2a3 g8e7` (2/200) · `e2e3 e7e5 f2f4 e5f4 g1e2 f4e3` (2/200)

## Regime B — `balanced-200.epd` (200 distinct openings, pure deterministic)

### Pairwise Jaccard board similarity

| Universe | Sim @+0 | Sim @+10 | Δ@+10 | Sim @+20 | Δ@+20 |
|---|---:|---:|---:|---:|---:|
| Home (Gen 4) | 0.5839 | 0.3334 | -0.2505 | 0.2111 | -0.3728 |
| Material only | 0.5839 | 0.4623 | -0.1215 | 0.3408 | -0.2431 |
| Equal Mass (4.43) | 0.5839 | 0.3376 | -0.2463 | 0.2108 | -0.3731 |
| Hunger (accretion) | 0.5839 | 0.3343 | -0.2496 | 0.2171 | -0.3667 |
| Anti-Gravity | 0.5839 | 0.3531 | -0.2307 | 0.2420 | -0.3418 |

### White piece spatial Shannon entropy (bits) & top-3 square concentration at +20 plies

| Universe | Q H (top3) | K H (top3) | R H (top3) | B H (top3) | N H (top3) | P H (top3) |
|---|---|---|---|---|---|---|
| Home (Gen 4) | 3.92 (42%: d2:16%, e2:14%, f3:11%) | 1.49 (87%: e1:75%, c1:6%, d1:6%) | 2.99 (69%: a1:32%, h1:28%, h3:9%) | 3.06 (70%: f1:34%, c1:23%, b2:13%) | 3.87 (48%: g1:21%, b1:14%, f3:13%) | 4.60 (24%: f2:9%, c2:8%, a2:6%) |
| Material only | 1.64 (83%: d1:77%, c2:3%, d2:3%) | 0.58 (97%: e1:92%, d1:3%, f2:2%) | 1.50 (95%: h1:49%, a1:43%, a2:3%) | 2.08 (88%: f1:43%, c1:41%, b2:4%) | 2.75 (72%: g1:33%, b1:28%, d2:11%) | 4.37 (26%: h3:9%, f3:8%, g3:8%) |
| Equal Mass (4.43) | 3.36 (54%: d1:36%, e2:9%, d3:9%) | 1.04 (95%: e1:82%, g1:8%, f2:5%) | 2.92 (71%: a1:33%, h1:29%, b1:9%) | 3.09 (66%: f1:28%, c1:27%, b2:11%) | 3.91 (42%: c3:19%, f3:13%, g1:11%) | 4.60 (24%: c2:9%, f2:8%, a2:6%) |
| Hunger (accretion) | 4.11 (39%: d2:16%, f3:12%, e2:11%) | 1.52 (88%: e1:75%, d1:9%, g1:4%) | 2.81 (75%: a1:36%, h1:32%, h3:7%) | 3.07 (69%: f1:34%, c1:26%, b2:8%) | 3.59 (54%: g1:23%, b1:20%, f3:11%) | 4.63 (23%: f2:9%, c2:8%, e3:6%) |
| Anti-Gravity | 2.18 (84%: d1:50%, c1:27%, f1:6%) | 2.14 (80%: e1:53%, d1:17%, f2:10%) | 2.94 (69%: h1:30%, a1:28%, b1:10%) | 2.83 (69%: f1:31%, c1:27%, b2:12%) | 3.88 (47%: g1:25%, e2:11%, b1:11%) | 4.46 (26%: d2:9%, c2:9%, g2:8%) |

### White Queen gravity wells at +10 and +20 plies

- **Home (Gen 4):** +10 plies H=3.44 bits [`d1` (16.7%), `f3` (16.7%), `d2` (14.6%)] · +20 plies H=3.92 bits [`d2` (16.5%), `e2` (13.9%), `f3` (11.4%)]
- **Material only:** +10 plies H=0.94 bits [`d1` (85.9%), `b3` (5.1%), `h5` (3.0%)] · +20 plies H=1.64 bits [`d1` (76.8%), `c2` (3.2%), `d2` (3.2%)]
- **Equal Mass (4.43):** +10 plies H=2.54 bits [`d1` (56.7%), `d2` (6.7%), `f3` (6.7%)] · +20 plies H=3.36 bits [`d1` (35.9%), `e2` (9.0%), `d3` (9.0%)]
- **Hunger (accretion):** +10 plies H=3.67 bits [`f3` (18.0%), `d2` (15.0%), `d1` (14.0%)] · +20 plies H=4.11 bits [`d2` (15.7%), `f3` (12.4%), `e2` (11.2%)]
- **Anti-Gravity:** +10 plies H=1.58 bits [`d1` (72.0%), `c1` (13.0%), `f1` (4.0%)] · +20 plies H=2.18 bits [`d1` (50.5%), `c1` (27.3%), `f1` (6.1%)]

Total elapsed: 207.3s (`scripts/audit/attractor_audit.py`).
