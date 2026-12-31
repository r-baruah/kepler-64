# Phase-by-Phase Stockfish Gap Audit

Compares `30` distinct balanced games per universe (Kepler depth 4, zero jitter, `balanced-200.epd`, seed `20261221`) against **Stockfish 19** at depth 10, evaluating every ply up to ply 80.

Phases: **early** = plies 1–16 after opening; **middle** = plies 17–46; **late** = ply 47+ or ≤ 12 pieces on the board. Move types: **tactical** = capture or promotion; **quiet** = all other moves. Clamped CPL caps scores at ±1000 cp; raw CPL uses unclamped cp (mate ±10000 cp).

## Overall

| Universe | Plies | Mean CPL (raw) | Median CPL (raw) | Exact SF match | Good (≤30 cp) | Blunder (≥200 cp) |
|---|---:|---:|---:|---:|---:|---:|
| Home (Gen 4) | 2257 | 51.0 (59.2) | 10.0 (10.0) | 39.4% | 59.2% | 5.8% |
| Material only | 2207 | 85.2 (98.0) | 51.0 (52.0) | 27.3% | 42.3% | 11.9% |

## By game phase

| Universe | Phase | Plies | Mean CPL (raw) | Median CPL (raw) | Exact SF match | Good (≤30 cp) | Blunder (≥200 cp) |
|---|---|---:|---:|---:|---:|---:|---:|
| Home (Gen 4) | early | 480 | 58.2 (58.2) | 35.0 (35.0) | 29.2% | 48.5% | 5.4% |
| Home (Gen 4) | middle | 899 | 53.1 (53.1) | 8.0 (8.0) | 40.4% | 58.5% | 6.2% |
| Home (Gen 4) | late | 878 | 44.9 (66.0) | 0.0 (0.0) | 44.1% | 65.7% | 5.6% |
| Material only | early | 480 | 68.3 (68.3) | 51.0 (51.0) | 18.5% | 39.2% | 5.2% |
| Material only | middle | 882 | 97.0 (108.0) | 61.5 (62.0) | 28.2% | 39.3% | 15.6% |
| Material only | late | 845 | 82.4 (104.4) | 38.0 (39.0) | 31.4% | 47.2% | 11.8% |

## By move type (tactical vs. quiet)

| Universe | Type | Plies | Mean CPL (raw) | Median CPL (raw) | Exact SF match | Good (≤30 cp) | Blunder (≥200 cp) |
|---|---|---:|---:|---:|---:|---:|---:|
| Home (Gen 4) | tactical | 555 | 31.4 (31.8) | 0.0 (0.0) | 65.2% | 76.8% | 4.3% |
| Home (Gen 4) | quiet | 1702 | 57.4 (68.2) | 23.0 (23.0) | 31.0% | 53.5% | 6.3% |
| Material only | tactical | 514 | 54.7 (73.4) | 0.0 (0.0) | 54.3% | 64.0% | 8.8% |
| Material only | quiet | 1693 | 94.4 (105.5) | 64.0 (64.0) | 19.1% | 35.7% | 12.9% |

Total elapsed: 111.4s (`scripts/audit/phase_gap_audit.py`).
