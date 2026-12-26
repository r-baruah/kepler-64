# Scripts

## Active v1 Engine (`engine/`)

All v1 audit and research scripts default to the release binaries under `engine/target/release/` (`kepler`, `kepler-train`), and accept environment overrides:

- `KEPLER_BIN` — path to `kepler` UCI binary
- `KEPLER_TRAIN_BIN` — path to `kepler-train` binary
- `KEPLER_STOCKFISH` — path to Stockfish binary (required by `era_style_audit.py` and `phase_gap_audit.py`)

Subdirectories:

- `scripts/audit/` — v1 behavioral, style, endgame, Chess960, opening, attractor, round-robin, and clock audits (`*.py`, excluding `v0_*.py`).
- `scripts/research/roche/` — Node WASM + Python Roche-law diagnostic scripts (`probe.cjs`, `analyse.py`).
- `scripts/bench/` — standalone browser benchmark (`phone-bench.html`, F34).
- `scripts/compute/` — `sync-compute-repo.sh` for syncing `engine/` to `kepler-64-compute`.

## Frozen v0 Baseline (`kepler64/`)

The top-level scripts (`train.py`, `benchmarks.py`, `credibility_gate.py`, `distill_posterior.py`, `generate_replay.py`) and `scripts/audit/v0_*.py` target the frozen v0 Python + JAX engine (`kepler64/`) and remain at their original paths for historical reproducibility.
