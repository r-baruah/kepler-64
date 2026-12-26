# Romantic vs. Positional Era Agreement Audit

Compares **Home (Gen 4, depth 6)**, **Material only (depth 6)**, and **Stockfish 19 (depth 10)** across 6 canonical human games (372 plies total).

## Aggregated by era

| Era | Plies | Home all (win) | Material all (win) | Stockfish all (win) | Home == SF | Mat == SF |
|---|---:|---:|---:|---:|---:|---:|
| Romantic | 160 | 48.1% (46.9%) | 47.5% (48.1%) | 58.1% (67.9%) | 43.8% | 39.4% |
| Positional | 212 | 24.5% (29.0%) | 18.4% (18.7%) | 46.7% (56.1%) | 27.8% | 23.1% |

## Per game

| Game | Era | Plies | Home all (win) | Material all (win) | SF all (win) | Home == SF |
|---|---|---:|---:|---:|---:|---:|
| Opera Game (Morphy, 1858) | romantic | 33 | 51.5% (64.7%) | 54.5% (58.8%) | 57.6% (82.4%) | 45.5% |
| Immortal Game (Anderssen, 1851) | romantic | 45 | 46.7% (39.1%) | 42.2% (34.8%) | 53.3% (65.2%) | 42.2% |
| Game of the Century (Fischer, 1956) | romantic | 82 | 47.6% (43.9%) | 47.6% (51.2%) | 61.0% (63.4%) | 43.9% |
| Immortal Zugzwang (Nimzowitsch, 1923) | positional | 50 | 30.0% (24.0%) | 22.0% (16.0%) | 44.0% (48.0%) | 38.0% |
| Rubinstein vs. Salwe (1908) | positional | 75 | 34.7% (44.7%) | 26.7% (23.7%) | 48.0% (52.6%) | 34.7% |
| Karpov vs. Unzicker (1974) | positional | 87 | 12.6% (18.2%) | 9.2% (15.9%) | 47.1% (63.6%) | 16.1% |

Total elapsed: 75.9s (`scripts/audit/era_style_audit.py`).
