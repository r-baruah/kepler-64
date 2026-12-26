#!/usr/bin/env python3
"""Chess960 / scrambled-board probe (F49).

Generates deterministic legal Chess960 back ranks (opposite-color bishops,
king between rooks, mirrored for White and Black, castling '-') and runs:
  1. Strength test: `kepler-train sprt-shard` Home (Gen 4) vs. Material only
     (paired openings, depth 4; defaults to 100 positions = 200 games to satisfy
     the 200-game Elo gate).
  2. Behavioral adaptation: `kepler-train selfplay` Home (Gen 4) (1 unique
     deterministic game per back rank, depth 3, zero jitter) measuring
     early-queen rate, center occupation at ply 20, first-move diversity,
     and mean plies.

Writes engine/results/chess960-probe.json and engine/results/chess960-probe.md.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behavior import CENTER_SQS, apply_uci, parse_fen_board, resolve_kepler_train_bin  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
KEPLER_TRAIN = resolve_kepler_train_bin(REPO)
HOME_GEN = REPO / "engine" / "data" / "generations" / "gen-004.json"
MAT_GEN = REPO / "engine" / "data" / "ablations" / "gen001-material-only.json"

SEED = 20261222
DEFAULT_POSITIONS = 100
THREADS = 6
STANDARD_RANK = "RNBQKBNR"
PENTA_SCORES = (0.0, 0.25, 0.5, 0.75, 1.0)


def all_chess960_ranks() -> list[str]:
    ranks = []
    for b1 in (1, 3, 5, 7):
        for b2 in (0, 2, 4, 6):
            rem = [i for i in range(8) if i not in (b1, b2)]
            for q in rem:
                rem2 = [i for i in rem if i != q]
                for idx_n1 in range(len(rem2)):
                    for idx_n2 in range(idx_n1 + 1, len(rem2)):
                        n1, n2 = rem2[idx_n1], rem2[idx_n2]
                        rkr = [i for i in rem2 if i not in (n1, n2)]
                        arr = [""] * 8
                        arr[b1] = "B"
                        arr[b2] = "B"
                        arr[q] = "Q"
                        arr[n1] = "N"
                        arr[n2] = "N"
                        arr[rkr[0]] = "R"
                        arr[rkr[1]] = "K"
                        arr[rkr[2]] = "R"
                        ranks.append("".join(arr))
    ranks.sort()
    return ranks


def rank_to_fen(back: str) -> str:
    return f"{back.lower()}/pppppppp/8/8/8/8/PPPPPPPP/{back} w - - 0 1"


def elo_from_score(s: float) -> float:
    s_c = min(max(s, 1e-4), 1.0 - 1e-4)
    return -400.0 * math.log10(1.0 / s_c - 1.0)


def elo_from_pentanomial(penta: list[int]) -> tuple[float, float, float]:
    """Compute logistic Elo and 95% Wilson CI from pentanomial pair counts."""
    if not penta or sum(penta) == 0:
        return 0.0, 0.0, 0.0
    reg = [1e-3 if c == 0 else float(c) for c in penta]
    n_pairs = sum(reg)
    mean = sum(c * s for c, s in zip(reg, PENTA_SCORES)) / n_pairs
    var = sum(c * (s - mean) ** 2 for c, s in zip(reg, PENTA_SCORES)) / n_pairs
    se = math.sqrt(var / n_pairs)

    raw_n = sum(penta)
    raw_mean = sum(c * s for c, s in zip(penta, PENTA_SCORES)) / raw_n

    z = 1.959964
    if se <= 0.0 or mean <= 0.0 or mean >= 1.0:
        elo = elo_from_score(raw_mean)
        return round(elo, 1), round(elo, 1), round(elo, 1)

    n_eff = max(1.0, (mean * (1.0 - mean)) / (se * se))
    denom = 1.0 + (z * z) / n_eff
    center = (mean + (z * z) / (2.0 * n_eff)) / denom
    half = (z * math.sqrt((mean * (1.0 - mean)) / n_eff + (z * z) / (4.0 * n_eff * n_eff))) / denom
    lo_p = max(1e-4, center - half)
    hi_p = min(1.0 - 1e-4, center + half)
    return (
        round(elo_from_score(raw_mean), 1),
        round(elo_from_score(lo_p), 1),
        round(elo_from_score(hi_p), 1),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Chess960 / scrambled-board physics probe.")
    ap.add_argument("--positions", type=int, default=DEFAULT_POSITIONS, help="Unique Chess960 positions (>=100 for 200-game Elo gate)")
    ap.add_argument("--seed", type=int, default=SEED, help="RNG seed")
    ap.add_argument("--threads", type=int, default=THREADS, help="Worker threads")
    args = ap.parse_args()

    num_pos = args.positions
    if num_pos < 100:
        print(
            f"Warning: --positions {num_pos} yields {num_pos * 2} games (< 200); "
            "Elo intervals are unreliable below 200 games (docs/v1/04_TRAINING_AND_GATES.md).",
            file=sys.stderr,
        )

    t0 = time.time()
    pool = [r for r in all_chess960_ranks() if r != STANDARD_RANK]
    assert len(pool) == 959
    if num_pos > len(pool):
        raise SystemExit(f"--positions must be <= {len(pool)}")
    rng = random.Random(args.seed)
    chosen = rng.sample(pool, num_pos)

    with tempfile.TemporaryDirectory(prefix="kepler_960_") as td:
        tmp = Path(td)
        epd_path = tmp / f"chess960-{num_pos}.epd"
        epd_path.write_text("\n".join(rank_to_fen(r) for r in chosen) + "\n")

        # 1. Strength: Home vs Material-only (paired games, depth 4)
        sprt_out = tmp / "sprt.json"
        subprocess.run([
            str(KEPLER_TRAIN), "sprt-shard",
            "--a", str(HOME_GEN),
            "--b", str(MAT_GEN),
            "--openings", str(epd_path),
            "--depth", "4",
            "--pairs", str(num_pos),
            "--threads", str(args.threads),
            "--seed", str(args.seed),
            "--out", str(sprt_out),
        ], check=True)
        sprt = json.loads(sprt_out.read_text())
        wdl = sprt["wdl"]
        penta = sprt["pentanomial"]
        w, d, l = wdl["w"], wdl["d"], wdl["l"]
        tot = w + d + l
        score_pct = round(100.0 * (w + 0.5 * d) / tot, 1)
        elo, elo_lo, elo_hi = elo_from_pentanomial(penta)

        # 2. Behavioral adaptation: 1 unique deterministic game per back rank
        # (selfplay assigns openings[(off + i // 2) % len], so run 2*num_pos and dedupe).
        sp_out = tmp / "selfplay.jsonl"
        subprocess.run([
            str(KEPLER_TRAIN), "selfplay",
            "--gen", str(HOME_GEN),
            "--openings", str(epd_path),
            "--games", str(num_pos * 2),
            "--depth", "3",
            "--threads", str(args.threads),
            "--max-plies", "100",
            "--explore-plies", "0",
            "--seed", str(args.seed),
            "--out", str(sp_out),
        ], check=True)
        seen_fens: set[str] = set()
        games: list[dict] = []
        for line in sp_out.read_text().splitlines():
            if not line.strip():
                continue
            g = json.loads(line)
            if g["fen"] not in seen_fens:
                seen_fens.add(g["fen"])
                games.append(g)

    early_q = 0
    sides = 0
    center_p20 = 0
    center_n = 0
    first_moves_by_rank: dict[str, str] = {}
    first_move_types: Counter[str] = Counter()
    total_plies = 0
    draws = 0
    mates = 0

    for g in games:
        moves = g["moves"]
        total_plies += len(moves)
        if g.get("result") == "1/2-1/2":
            draws += 1
        if g.get("reason") == "checkmate":
            mates += 1
        board = parse_fen_board(g["fen"])
        back = g["fen"].split()[0].split("/")[-1]
        sides += 2
        wq = bq = False
        for idx, uci in enumerate(moves, start=1):
            info = apply_uci(board, uci)
            if idx == 1:
                first_moves_by_rank[back] = uci
                first_move_types[info["piece"] or "?"] += 1
            if idx <= 10:
                if info["piece"] == "Q" and not wq:
                    wq = True
                elif info["piece"] == "q" and not bq:
                    bq = True
            if idx == 20:
                center_n += 1
                center_p20 += sum(1 for (r, f) in CENTER_SQS if board[r][f] is not None)
        early_q += int(wq) + int(bq)

    unique_first_moves = len(set(first_moves_by_rank.values()))
    pawn_first = first_move_types.get("P", 0)
    beh = {
        "games": len(games),
        "positions": num_pos,
        "mean_plies": round(total_plies / len(games), 1),
        "draw_pct": round(100.0 * draws / len(games), 1),
        "mate_pct": round(100.0 * mates / len(games), 1),
        "early_queen_pct": round(100.0 * early_q / sides, 1),
        "center_pieces_ply20": round(center_p20 / center_n, 2) if center_n else 0.0,
        "unique_first_moves": unique_first_moves,
        "pawn_first_moves": pawn_first,
        "sample_first_moves": [
            {"back_rank": r, "first_move": first_moves_by_rank[r]}
            for r in chosen[:8]
            if r in first_moves_by_rank
        ],
    }

    reliable = tot >= 200
    payload = {
        "kind": "chess960-probe",
        "created": time.strftime("%Y-%m-%d"),
        "setup": {
            "seed": args.seed,
            "positions": num_pos,
            "back_ranks": chosen,
        },
        "strength_home_vs_material": {
            "depth": 4,
            "games": tot,
            "pentanomial": penta,
            "w": w,
            "d": d,
            "l": l,
            "score_pct": score_pct,
            "elo": elo,
            "elo_lo95": elo_lo,
            "elo_hi95": elo_hi,
            "reliable": reliable,
        },
        "home_behavior": beh,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_json = REPO / "engine" / "results" / "chess960-probe.json"
    out_md = REPO / "engine" / "results" / "chess960-probe.md"
    out_json.write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# Scrambled-Board (Chess960-style) Physics Probe",
        "",
        f"Tests **Home (Gen 4)** on `{num_pos}` deterministic legal Chess960 back ranks (seed `{args.seed}`, castling disabled).",
        "",
        f"## Strength: Home (Gen 4) vs. Material only (depth 4, {tot} games)",
        "",
        f"- **Result:** `{w}W / {d}D / {l}L` (**{score_pct}%**, pentanomial `{penta}`)",
        f"- **Elo estimate (pentanomial Wilson 95% CI):** **`+{elo}`** `[+{elo_lo}, +{elo_hi}]`"
        + ("" if reliable else " _(unreliable: < 200 games)_"),
        "",
        f"## Behavioral adaptation: Home self-play (depth 3, {len(games)} unique games, zero jitter)",
        "",
        f"- **Early queen rate (≤5 moves):** **{beh['early_queen_pct']}%** (standard Chess Home: `71.5%`)",
        f"- **Center occupation at ply 20:** **{beh['center_pieces_ply20']}** pieces (standard Chess Home: `1.68`)",
        f"- **First-move diversity:** **{unique_first_moves} / {num_pos}** distinct opening moves (`{pawn_first}/{len(games)}` games opened with a pawn)",
        f"- **Mean plies:** `{beh['mean_plies']}` · **Draws:** `{beh['draw_pct']}%` · **Checkmates:** `{beh['mate_pct']}%`",
        "",
        "### Sample scrambled starts & Home's deterministic first move",
        "",
        "| Back rank | 1st move |",
        "|---|---|",
    ]
    for s in beh["sample_first_moves"]:
        lines.append(f"| `{s['back_rank']}` | `{s['first_move']}` |")
    lines += ["", f"Total elapsed: {payload['elapsed_s']:.1f}s (`scripts/audit/chess960_probe.py`)."]
    out_md.write_text("\n".join(lines) + "\n")
    print(f"Strength: {w}W/{d}D/{l}L ({score_pct}%, +{elo} [{elo_lo}, {elo_hi}])")
    print(f"Behavior: earlyQ={beh['early_queen_pct']}% center20={beh['center_pieces_ply20']} uniq1st={unique_first_moves}/{num_pos}")
    print(f"Wrote {out_json} and {out_md} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
