#!/usr/bin/env python3
"""The Multiverse Round-Robin — Elo World style tournament across all 10 playable universes.

Plays every unordered pair of the 10 website universes (45 matchups) using
`kepler-train sprt-shard` (in-process deterministic self-play on balanced-200.epd,
both colours per opening). Writes:
  - engine/results/multiverse-round-robin.json
  - engine/results/multiverse-round-robin.md
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behavior import resolve_kepler_train_bin  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TRAIN = resolve_kepler_train_bin(REPO)
OPENINGS = REPO / "engine" / "data" / "openings" / "balanced-200.epd"
DATA = REPO / "engine" / "data"
OUT_JSON = REPO / "engine" / "results" / "multiverse-round-robin.json"
OUT_MD = REPO / "engine" / "results" / "multiverse-round-robin.md"

UNIVERSES = [
    ("champion", "Home", "generations/gen-004.json"),
    ("equal-start", "Genesis", "ablations/control-equal-masses-a-candidate.json"),
    ("gen-0", "First Light", "generations/gen-000.json"),
    ("accretion", "Hunger", "ablations/gen004-accretion.json"),
    ("strong-roche", "Roche", "ablations/gen004-strong-roche.json"),
    ("tidal-load", "Undertow", "ablations/gen004-tidal.json"),
    ("antigravity", "Anti-Gravity", "ablations/gen004-antigravity.json"),
    ("equal-mass", "Equal Mass", "ablations/gen004-equal-mass.json"),
    ("vacuum", "Vacuum", "ablations/gen004-vacuum.json"),
    ("short-light", "Short Light", "ablations/gen004-c1.json"),
]

DEPTH = 3
PAIRS_PER_MATCHUP = 12  # 24 games per pair -> 216 games per universe, 1,080 total
THREADS = 6
BASE_SEED = 20261219


def run_matchup(a_path: Path, b_path: Path, seed: int) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp = tf.name
    try:
        cmd = [
            str(TRAIN),
            "sprt-shard",
            "--a",
            str(a_path),
            "--b",
            str(b_path),
            "--openings",
            str(OPENINGS),
            "--depth",
            str(DEPTH),
            "--pairs",
            str(PAIRS_PER_MATCHUP),
            "--threads",
            str(THREADS),
            "--seed",
            str(seed),
            "--out",
            tmp,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(Path(tmp).read_text())
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def main() -> None:
    t0 = time.time()
    n = len(UNIVERSES)
    total_pairs = n * (n - 1) // 2
    totals = {
        slug: {"slug": slug, "name": name, "file": rel, "w": 0, "d": 0, "l": 0, "games": 0, "points": 0.0}
        for slug, name, rel in UNIVERSES
    }
    matrix: dict[str, dict[str, dict | None]] = {slug: {s2: None for s2, _, _ in UNIVERSES} for slug, _, _ in UNIVERSES}
    matchups: list[dict] = []

    idx = 0
    for i in range(n):
        slug_a, name_a, rel_a = UNIVERSES[i]
        for j in range(i + 1, n):
            slug_b, name_b, rel_b = UNIVERSES[j]
            idx += 1
            seed = BASE_SEED + idx * 101
            shard = run_matchup(DATA / rel_a, DATA / rel_b, seed)
            w = shard["wdl"]["w"]
            d = shard["wdl"]["d"]
            l = shard["wdl"]["l"]
            games = w + d + l
            pts_a = w + 0.5 * d
            pts_b = l + 0.5 * d

            totals[slug_a]["w"] += w
            totals[slug_a]["d"] += d
            totals[slug_a]["l"] += l
            totals[slug_a]["games"] += games
            totals[slug_a]["points"] += pts_a

            totals[slug_b]["w"] += l
            totals[slug_b]["d"] += d
            totals[slug_b]["l"] += w
            totals[slug_b]["games"] += games
            totals[slug_b]["points"] += pts_b

            matrix[slug_a][slug_b] = {"w": w, "d": d, "l": l, "score": round(pts_a / games, 4)}
            matrix[slug_b][slug_a] = {"w": l, "d": d, "l": w, "score": round(pts_b / games, 4)}
            matchups.append(
                {
                    "a": slug_a,
                    "b": slug_b,
                    "w": w,
                    "d": d,
                    "l": l,
                    "games": games,
                    "score_a": round(pts_a / games, 4),
                    "seed": seed,
                }
            )
            print(f"[{idx:2d}/{total_pairs}] {name_a:12s} vs {name_b:12s} -> {w:2d}-{d:2d}-{l:2d} ({pts_a / games * 100:5.1f}%)", flush=True)

    standings = []
    for row in totals.values():
        g = row["games"]
        score_pct = round((row["points"] / g) * 100, 1)
        vs_home = matrix[row["slug"]]["champion"]
        standings.append(
            {
                **row,
                "score_pct": score_pct,
                "vs_home": vs_home,
            }
        )
    standings.sort(key=lambda r: (-r["points"], -r["w"], r["name"]))
    for rank, row in enumerate(standings, 1):
        row["rank"] = rank

    elapsed = round(time.time() - t0, 1)
    doc = {
        "kind": "multiverse-round-robin",
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "setup": {
            "universes": n,
            "matchups": total_pairs,
            "pairs_per_matchup": PAIRS_PER_MATCHUP,
            "games_per_matchup": PAIRS_PER_MATCHUP * 2,
            "games_per_universe": (n - 1) * PAIRS_PER_MATCHUP * 2,
            "total_games": total_pairs * PAIRS_PER_MATCHUP * 2,
            "depth": DEPTH,
            "openings": "engine/data/openings/balanced-200.epd",
            "seed_base": BASE_SEED,
            "deterministic": True,
            "elapsed_seconds": elapsed,
        },
        "standings": standings,
        "matrix": matrix,
        "matchups": matchups,
    }
    OUT_JSON.write_text(json.dumps(doc, indent=2) + "\n")

    lines = [
        "# Multiverse Round-Robin",
        "",
        f"All {n} playable universes played a full deterministic round-robin at depth {DEPTH}: "
        f"{PAIRS_PER_MATCHUP * 2} games per pairing ({PAIRS_PER_MATCHUP} balanced openings, both colours), "
        f"{doc['setup']['games_per_universe']} games per universe, **{doc['setup']['total_games']:,} games total**.",
        "",
        "| Rank | Universe | Points | Score | W / D / L | vs. Home |",
        "|---:|---|---:|---:|---|---|",
    ]
    for r in standings:
        vh = "—" if r["vs_home"] is None else f"{r['vs_home']['w']}-{r['vs_home']['d']}-{r['vs_home']['l']} ({round(r['vs_home']['score']*100)}%)"
        lines.append(f"| {r['rank']} | **{r['name']}** | {r['points']:.1f} / {r['games']} | **{r['score_pct']:.1f}%** | {r['w']} / {r['d']} / {r['l']} | {vh} |")
    lines.append("")
    lines.append(f"Generated in {elapsed}s on {THREADS} threads (`scripts/audit/multiverse_round_robin.py`).")
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_JSON} and {OUT_MD} in {elapsed}s")


if __name__ == "__main__":
    main()
