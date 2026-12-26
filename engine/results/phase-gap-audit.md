# Phase-by-Phase Stockfish Gap Audit

Compares `30` balanced games per universe (Kepler depth 4, zero jitter, `balanced-200.epd`, seed `20261221`) against **Stockfish 19** at depth 10, sampling every second ply up to ply 80.

Phases: **early** = plies 1–16 after opening; **middle** = plies 17–46; **late** = ply 47+ or ≤ 12 pieces on the board. Move types: **tactical** = capture or promotion; **quiet** = all other moves. Mate scores clamped to ±1000 cp.

## Overall

| Universe | Plies | Mean CPL | Median CPL | Exact SF match | Good (≤30 cp) | Blunder (≥200 cp) |
|---|---:|---:|---:|---:|---:|---:|
| Home (Gen 4) | 1124 | 46.4 | 1.0 | 42.4% | 61.7% | 5.2% |
| Material only | 1140 | 81.7 | 48.5 | 27.5% | 43.6% | 11.2% |

## By game phase

| Universe | Phase | Plies | Mean CPL | Median CPL | Exact SF match | Good (≤30 cp) | Blunder (≥200 cp) |
|---|---|---:|---:|---:|---:|---:|---:|
| Home (Gen 4) | early | 240 | 46.1 | 27.0 | 32.5% | 52.1% | 4.2% |
| Home (Gen 4) | middle | 450 | 53.2 | 0.0 | 43.8% | 60.2% | 7.1% |
| Home (Gen 4) | late | 434 | 39.5 | 0.0 | 46.5% | 68.4% | 3.9% |
| Material only | early | 240 | 66.6 | 49.0 | 20.4% | 36.7% | 4.2% |
| Material only | middle | 434 | 96.4 | 63.0 | 26.7% | 40.1% | 16.4% |
| Material only | late | 466 | 75.9 | 29.5 | 31.8% | 50.4% | 10.1% |

## By move type (tactical vs. quiet)

| Universe | Type | Plies | Mean CPL | Median CPL | Exact SF match | Good (≤30 cp) | Blunder (≥200 cp) |
|---|---|---:|---:|---:|---:|---:|---:|
| Home (Gen 4) | tactical | 298 | 28.4 | 0.0 | 66.8% | 76.5% | 3.4% |
| Home (Gen 4) | quiet | 826 | 52.9 | 17.0 | 33.7% | 56.3% | 5.9% |
| Material only | tactical | 266 | 56.7 | 0.0 | 54.5% | 63.5% | 8.6% |
| Material only | quiet | 874 | 89.3 | 62.0 | 19.2% | 37.5% | 12.0% |

Total elapsed: 101.5s (`scripts/audit/phase_gap_audit.py`).
