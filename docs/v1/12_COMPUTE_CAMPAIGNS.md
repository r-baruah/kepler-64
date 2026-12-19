# 12 · Pre-Launch GitHub Compute Campaigns

Ready-to-dispatch work-unit campaigns for **`r-baruah/kepler-64-compute`** (4 vCPU × 20 concurrent jobs, free public GitHub Actions runners; see `08_DISTRIBUTED_COMPUTE.md`). After syncing `engine/` to `kepler-64-compute` and passing `determinism-check`, run these four campaigns and copy their reduced JSONs into `engine/results/`.

---

## Campaign 1 · Gen 4 Stockfish Ladder (+ Website Default-Level Measurement)
Closes the "Gen 4 has no ladder yet" and "website default level not measured yet" gaps.

- **Gen:** `engine/data/generations/gen-004.json`
- **Clock ladder:** `30+0.3`, 200 games per rung (10 shards × 20 games) against Stockfish 19 `UCI_LimitStrength` at `1500, 1700, 1900, 2100, 2300` → commit as `engine/results/ladder-gen004.json`.
- **Website Default-level rung:** Same `kepler-train match`, with `--nodes-a 400000` (Kepler fixed to the website's `Default` node budget) vs. Stockfish `UCI_Elo` `1700, 1900, 2100` (200 games each) → commit as `engine/results/ladder-gen004-web400k.json`.
- **Wall time on CI:** ~20–30 min total across 20 concurrent runners.

---

## Campaign 2 · Large-Scale Behavioral Audit (200 Games × 9 Universes)
Scales the local 24-game startpos behavioral audit (`engine/results/behavior-audit.json`) up to **200 games per universe** (1,800 games total) for tight confidence intervals.

Run as a 9-job GitHub Actions matrix (one job per universe, `--threads 4`):

```bash
printf 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - ; id "startpos";\n' > startpos.epd
./kepler-train selfplay \
  --gen "$GEN_FILE" \
  --openings startpos.epd \
  --games 200 \
  --depth 4 \
  --threads 4 \
  --explore-plies 6 \
  --seed 20261218 \
  --out "${SLUG}.jsonl"
```

Matrix targets (`SLUG` → `GEN_FILE`):
- `home` → `engine/data/generations/gen-004.json`
- `material` → `engine/data/ablations/gen001-material-only.json`
- `hunger` → `engine/data/ablations/gen004-accretion.json`
- `roche` → `engine/data/ablations/gen004-strong-roche.json`
- `undertow` → `engine/data/ablations/gen004-tidal.json`
- `antigravity` → `engine/data/ablations/gen004-antigravity.json`
- `equal-mass` → `engine/data/ablations/gen004-equal-mass.json`
- `vacuum` → `engine/data/ablations/gen004-vacuum.json`
- `short-light` → `engine/data/ablations/gen004-c1.json`

Reduce locally into committed results:
```bash
python3 scripts/audit/behavior.py --games 200 --input-dir path/to/downloaded-jsonl/
```

---

## Campaign 3 · Gauss's Law Phase Curve (1D `sigma` Sweep)
Measures playing strength vs. Home (`sigma = 0.577`) across the full range from **no spreading (`sigma = 0.0`)** to **exact flux conservation (`sigma = 1.0`)**.

Preset files are already committed in `engine/data/ablations/sigma-sweep/`:
`gen004-sigma-000.json`, `020`, `040`, `075`, `090`, `100`.

For each file, run 20 `sprt-shard` jobs × 50 opening pairs (= 2,000 games at depth 4) against `engine/data/generations/gen-004.json`:

```bash
./kepler-train sprt-shard \
  --a "engine/data/ablations/sigma-sweep/gen004-sigma-${SIG}.json" \
  --b engine/data/generations/gen-004.json \
  --openings engine/data/openings/balanced-200.epd \
  --pairs 50 \
  --seed "$SHARD_SEED" \
  --depth 4 \
  --threads 4 \
  --out "shard-${K}.json"

./kepler-train sprt-reduce --shards shard-*.json --elo0 -5 --elo1 5 --out "engine/results/sigma-sweep-${SIG}.json"
```

- **Wall time on CI:** ~3–4 min per `sigma` value (~20 min total).

---

## Campaign 4 · Non-Stockfish Reference Match (Full-Strength Open-Source Engine)
Addresses the critique that Stockfish `UCI_LimitStrength` plays artificial blunders by matching Gen 4 against a **full-strength, un-handicapped** open-source UCI engine around ~1800–2100 CCRL (for example **Rustic Alpha 3** — pure Rust, builds cleanly with `cargo`, ~1850 CCRL — or **Sungorus 1.4**, ~2300 CCRL).

```bash
# Example on ubuntu-latest runner (builds Rustic Alpha 3 or uses a pinned release binary):
./kepler-train match \
  --a ./kepler --a-opt "Generation=engine/data/generations/gen-004.json" \
  --b ./rustic-alpha3 \
  --openings engine/data/openings/balanced-200.epd \
  --pairs 100 \
  --tc 30+0.3 \
  --out engine/results/match-gen004-vs-rustic.json
```

Split across 10 shards × 10 pairs = 200 games (~10 min wall time on CI).
