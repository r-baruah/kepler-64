#!/usr/bin/env python3
"""Attractor & game-reproduction audit for Kepler-64.

Tests whether Kepler-64 merely replays deterministic lines from identical starts
or genuinely funnels distinct games into recurring geometric "attractor" setups.

Two regimes (200 games per universe per regime, depth 3, max_plies 100):
  Regime A (startpos, --explore-plies 6, 0.15 ku jitter):
    Measures exact game duplication, line collapse, transpositions (same board
    reached via different move histories), and vertical mirror symmetry.
  Regime B (balanced-200.epd, --explore-plies 0, pure deterministic):
    Measures spatial Shannon entropy and top-3 square concentration per White
    piece type, plus exact mean pairwise Jaccard board similarity at +0, +10,
    and +20 plies.

Zero external Python dependencies (stdlib only).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behavior import apply_uci, parse_fen_board, resolve_kepler_train_bin  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
KEPLER_TRAIN = resolve_kepler_train_bin(REPO)
OPENINGS_200 = REPO / "engine" / "data" / "openings" / "balanced-200.epd"
STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

UNIVERSES = [
    ("home", "Home (Gen 4)", "engine/data/generations/gen-004.json"),
    ("material", "Material only", "engine/data/ablations/gen001-material-only.json"),
    ("equal-mass", "Equal Mass (4.43)", "engine/data/ablations/gen004-equal-mass.json"),
    ("hunger", "Hunger (accretion)", "engine/data/ablations/gen004-accretion.json"),
    ("antigravity", "Anti-Gravity", "engine/data/ablations/gen004-antigravity.json"),
]

GAMES = 200
DEPTH = 3
MAX_PLIES = 100
THREADS = 6
SEED = 20261220
FILES = "abcdefgh"
PIECE_TYPES = ("Q", "K", "R", "B", "N", "P")


def rf_to_sq(r: int, f: int) -> str:
    return f"{FILES[f]}{r + 1}"


def board_key(board: list[list[str | None]]) -> str:
    parts: list[str] = []
    for r in range(7, -1, -1):
        empty = 0
        row_s = []
        for f in range(8):
            p = board[r][f]
            if p is None:
                empty += 1
            else:
                if empty:
                    row_s.append(str(empty))
                    empty = 0
                row_s.append(p)
        if empty:
            row_s.append(str(empty))
        parts.append("".join(row_s))
    return "/".join(parts)


def board_set(board: list[list[str | None]]) -> frozenset[tuple[int, int, str]]:
    s = set()
    for r in range(8):
        for f in range(8):
            p = board[r][f]
            if p is not None:
                s.add((r, f, p))
    return frozenset(s)


def is_full_mirror(board: list[list[str | None]]) -> bool:
    for r in range(4):
        mr = 7 - r
        for f in range(8):
            a = board[r][f]
            b = board[mr][f]
            if a is None and b is None:
                continue
            if a is None or b is None:
                return False
            if a.swapcase() != b:
                return False
    return True


def is_pawn_mirror(board: list[list[str | None]]) -> bool:
    for r in range(8):
        mr = 7 - r
        for f in range(8):
            a = board[r][f]
            b = board[mr][f]
            pa = a if a in ("P", "p") else None
            pb = b if b in ("P", "p") else None
            if pa is None and pb is None:
                continue
            if pa is None or pb is None:
                return False
            if pa.swapcase() != pb:
                return False
    return True


def mean_pairwise_jaccard(sets: list[frozenset[tuple[int, int, str]]]) -> float:
    n = len(sets)
    if n < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for i in range(n):
        a = sets[i]
        la = len(a)
        for j in range(i + 1, n):
            b = sets[j]
            inter = len(a & b)
            union = la + len(b) - inter
            if union:
                total += inter / union
            pairs += 1
    return total / pairs if pairs else 0.0


def shannon_entropy_bits(counter: Counter[str]) -> float:
    total = sum(counter.values())
    if total == 0:
        return 0.0
    h = 0.0
    for c in counter.values():
        p = c / total
        h -= p * math.log2(p)
    return h


def run_selfplay(gen_path: Path, openings_path: Path, explore_plies: int, out_path: Path) -> float:
    cmd = [
        str(KEPLER_TRAIN),
        "selfplay",
        "--gen", str(gen_path),
        "--openings", str(openings_path),
        "--games", str(GAMES),
        "--depth", str(DEPTH),
        "--threads", str(THREADS),
        "--max-plies", str(MAX_PLIES),
        "--explore-plies", str(explore_plies),
        "--seed", str(SEED),
        "--out", str(out_path),
    ]
    t0 = time.time()
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return time.time() - t0


def analyze_regime_a(path: Path) -> dict:
    games = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    n = len(games)
    move_lists = Counter(tuple(g["moves"]) for g in games)
    opening_6 = Counter(tuple(g["moves"][:6]) for g in games if len(g["moves"]) >= 6)

    target_plies = (6, 10, 16, 20)
    pos_counts: dict[int, Counter[str]] = {p: Counter() for p in target_plies}
    pos_prefixes: dict[int, dict[str, set[tuple[str, ...]]]] = {p: defaultdict(set) for p in target_plies}
    full_mirror: dict[int, int] = {10: 0, 20: 0}
    pawn_mirror: dict[int, int] = {10: 0, 20: 0}
    reached: dict[int, int] = {p: 0 for p in target_plies}

    for g in games:
        moves = g["moves"]
        board = parse_fen_board(g["fen"])
        for ply_idx, uci in enumerate(moves, start=1):
            apply_uci(board, uci)
            if ply_idx in target_plies:
                reached[ply_idx] += 1
                bk = board_key(board)
                pos_counts[ply_idx][bk] += 1
                pos_prefixes[ply_idx][bk].add(tuple(moves[:ply_idx]))
                if ply_idx in (10, 20):
                    if is_full_mirror(board):
                        full_mirror[ply_idx] += 1
                    if is_pawn_mirror(board):
                        pawn_mirror[ply_idx] += 1

    def top_pos(ply: int) -> dict:
        if not pos_counts[ply]:
            return {"count": 0, "pct": 0.0}
        _, c = pos_counts[ply].most_common(1)[0]
        return {"count": c, "pct": round(100.0 * c / reached[ply], 1)}

    return {
        "games": n,
        "unique_games": len(move_lists),
        "duplicate_games": n - len(move_lists),
        "reached": reached,
        "unique_pos_ply6": len(pos_counts[6]),
        "unique_pos_ply10": len(pos_counts[10]),
        "unique_pos_ply16": len(pos_counts[16]),
        "unique_pos_ply20": len(pos_counts[20]),
        "transpositions_ply10": sum(1 for s in pos_prefixes[10].values() if len(s) >= 2),
        "transpositions_ply20": sum(1 for s in pos_prefixes[20].values() if len(s) >= 2),
        "top_opening_6ply": [
            {"moves": " ".join(seq), "count": cnt, "pct": round(100.0 * cnt / n, 1)}
            for seq, cnt in opening_6.most_common(3)
        ],
        "top_pos_ply10": top_pos(10),
        "top_pos_ply20": top_pos(20),
        "full_mirror_ply10_pct": round(100.0 * full_mirror[10] / reached[10], 1) if reached[10] else 0.0,
        "full_mirror_ply20_pct": round(100.0 * full_mirror[20] / reached[20], 1) if reached[20] else 0.0,
        "pawn_mirror_ply10_pct": round(100.0 * pawn_mirror[10] / reached[10], 1) if reached[10] else 0.0,
        "pawn_mirror_ply20_pct": round(100.0 * pawn_mirror[20] / reached[20], 1) if reached[20] else 0.0,
    }


def analyze_regime_b(path: Path) -> dict:
    games = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    n = len(games)
    bsets: dict[int, list[frozenset[tuple[int, int, str]]]] = {0: [], 10: [], 20: []}
    sq_counts: dict[int, dict[str, Counter[str]]] = {
        ply: {pt: Counter() for pt in PIECE_TYPES} for ply in (10, 20)
    }

    for g in games:
        board = parse_fen_board(g["fen"])
        bsets[0].append(board_set(board))
        for ply_idx, uci in enumerate(g["moves"], start=1):
            apply_uci(board, uci)
            if ply_idx in (10, 20):
                bsets[ply_idx].append(board_set(board))
                for r in range(8):
                    for f in range(8):
                        p = board[r][f]
                        if p in PIECE_TYPES:
                            sq_counts[ply_idx][p][rf_to_sq(r, f)] += 1

    sim_p0 = mean_pairwise_jaccard(bsets[0])
    sim_p10 = mean_pairwise_jaccard(bsets[10])
    sim_p20 = mean_pairwise_jaccard(bsets[20])

    pieces: dict[str, dict] = {}
    for ply in (10, 20):
        ply_key = f"ply_{ply}"
        pieces[ply_key] = {}
        for pt in PIECE_TYPES:
            ctr = sq_counts[ply][pt]
            tot = sum(ctr.values())
            top3 = ctr.most_common(3)
            top3_sum = sum(c for _, c in top3)
            pieces[ply_key][pt] = {
                "total": tot,
                "entropy_bits": round(shannon_entropy_bits(ctr), 3),
                "top3_pct": round(100.0 * top3_sum / tot, 1) if tot else 0.0,
                "top3": [
                    {"sq": sq, "count": c, "pct": round(100.0 * c / tot, 1)}
                    for sq, c in top3
                ],
            }

    return {
        "games": n,
        "reached_ply10": len(bsets[10]),
        "reached_ply20": len(bsets[20]),
        "jaccard_sim_p0": round(sim_p0, 4),
        "jaccard_sim_p10": round(sim_p10, 4),
        "jaccard_sim_p20": round(sim_p20, 4),
        "delta_sim_p10": round(sim_p10 - sim_p0, 4),
        "delta_sim_p20": round(sim_p20 - sim_p0, 4),
        "white_pieces": pieces,
    }


def write_markdown(data: dict, out_md: Path) -> None:
    lines: list[str] = []
    lines.append("# Attractor & Game-Reproduction Audit")
    lines.append("")
    lines.append(
        f"Tests game duplication, transposition funneling, mirror symmetry, piece spatial entropy, "
        f"and pairwise board similarity across {len(UNIVERSES)} universes "
        f"({GAMES} games/universe/regime, depth {DEPTH}, max_plies {MAX_PLIES}, seed `{SEED}`)."
    )
    lines.append("")
    lines.append("## Regime A — `startpos` with small opening jitter (`explore_plies=6`, `0.15 ku`)")
    lines.append("")
    lines.append(
        "| Universe | Unique games | Dups | Uniq @p6 | Uniq @p10 | Uniq @p16 | Uniq @p20 | "
        "Transp @p10 | Transp @p20 | Top @p10 | Full mirror @p10 | Pawn mirror @p10 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for u in data["universes"]:
        a = u["regime_a"]
        lines.append(
            f"| {u['name']} | {a['unique_games']}/{a['games']} | {a['duplicate_games']} | "
            f"{a['unique_pos_ply6']} | {a['unique_pos_ply10']} | {a['unique_pos_ply16']} | {a['unique_pos_ply20']} | "
            f"{a['transpositions_ply10']} | {a['transpositions_ply20']} | "
            f"{a['top_pos_ply10']['count']} ({a['top_pos_ply10']['pct']}%) | "
            f"{a['full_mirror_ply10_pct']}% | {a['pawn_mirror_ply10_pct']}% |"
        )
    lines.append("")
    lines.append("### Most-repeated 6-ply openings (Regime A)")
    lines.append("")
    for u in data["universes"]:
        tops = u["regime_a"]["top_opening_6ply"]
        top_str = " · ".join(f"`{t['moves']}` ({t['count']}/{u['regime_a']['games']})" for t in tops)
        lines.append(f"- **{u['name']}:** {top_str}")
    lines.append("")
    lines.append("## Regime B — `balanced-200.epd` (200 distinct openings, pure deterministic)")
    lines.append("")
    lines.append("### Pairwise Jaccard board similarity")
    lines.append("")
    lines.append("| Universe | Sim @+0 | Sim @+10 | Δ@+10 | Sim @+20 | Δ@+20 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for u in data["universes"]:
        b = u["regime_b"]
        lines.append(
            f"| {u['name']} | {b['jaccard_sim_p0']:.4f} | {b['jaccard_sim_p10']:.4f} | "
            f"{b['delta_sim_p10']:+.4f} | {b['jaccard_sim_p20']:.4f} | {b['delta_sim_p20']:+.4f} |"
        )
    lines.append("")
    lines.append("### White piece spatial Shannon entropy (bits) & top-3 square concentration at +20 plies")
    lines.append("")
    lines.append("| Universe | Q H (top3) | K H (top3) | R H (top3) | B H (top3) | N H (top3) | P H (top3) |")
    lines.append("|---|---|---|---|---|---|---|")
    for u in data["universes"]:
        p20 = u["regime_b"]["white_pieces"]["ply_20"]
        cells = []
        for pt in PIECE_TYPES:
            d = p20[pt]
            sq_summary = ", ".join(f"{x['sq']}:{x['pct']:.0f}%" for x in d["top3"])
            cells.append(f"{d['entropy_bits']:.2f} ({d['top3_pct']:.0f}%: {sq_summary})")
        lines.append(f"| {u['name']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("### White Queen gravity wells at +10 and +20 plies")
    lines.append("")
    for u in data["universes"]:
        q10 = u["regime_b"]["white_pieces"]["ply_10"]["Q"]
        q20 = u["regime_b"]["white_pieces"]["ply_20"]["Q"]
        s10 = ", ".join(f"`{x['sq']}` ({x['pct']}%)" for x in q10["top3"])
        s20 = ", ".join(f"`{x['sq']}` ({x['pct']}%)" for x in q20["top3"])
        lines.append(
            f"- **{u['name']}:** +10 plies H={q10['entropy_bits']:.2f} bits [{s10}] · "
            f"+20 plies H={q20['entropy_bits']:.2f} bits [{s20}]"
        )
    lines.append("")
    lines.append(f"Total elapsed: {data['elapsed_s']:.1f}s (`scripts/audit/attractor_audit.py`).")
    out_md.write_text("\n".join(lines) + "\n")


def main() -> None:
    t_start = time.time()
    out_json = REPO / "engine" / "results" / "attractor-audit.json"
    out_md = REPO / "engine" / "results" / "attractor-audit.md"

    with tempfile.TemporaryDirectory(prefix="kepler_attractor_") as td:
        tmp_dir = Path(td)
        startpos_epd = tmp_dir / "startpos.epd"
        startpos_epd.write_text(f"{STARTPOS_FEN}\n")

        results = []
        for slug, name, rel_gen in UNIVERSES:
            gen_path = REPO / rel_gen
            out_a = tmp_dir / f"{slug}_a.jsonl"
            out_b = tmp_dir / f"{slug}_b.jsonl"
            dt_a = run_selfplay(gen_path, startpos_epd, explore_plies=6, out_path=out_a)
            dt_b = run_selfplay(gen_path, OPENINGS_200, explore_plies=0, out_path=out_b)
            res_a = analyze_regime_a(out_a)
            res_b = analyze_regime_b(out_b)
            print(
                f"{name:20s} | A: {dt_a:4.1f}s uniq={res_a['unique_games']}/{GAMES} "
                f"p10={res_a['unique_pos_ply10']} transp10={res_a['transpositions_ply10']} | "
                f"B: {dt_b:4.1f}s sim0={res_b['jaccard_sim_p0']:.3f} sim10={res_b['jaccard_sim_p10']:.3f} "
                f"sim20={res_b['jaccard_sim_p20']:.3f}",
                flush=True,
            )
            results.append({
                "slug": slug,
                "name": name,
                "gen_file": rel_gen,
                "elapsed_a_s": round(dt_a, 2),
                "elapsed_b_s": round(dt_b, 2),
                "regime_a": res_a,
                "regime_b": res_b,
            })

    payload = {
        "kind": "attractor-audit",
        "created": time.strftime("%Y-%m-%d"),
        "setup": {
            "games_per_regime": GAMES,
            "total_games": GAMES * len(UNIVERSES) * 2,
            "depth": DEPTH,
            "max_plies": MAX_PLIES,
            "threads": THREADS,
            "seed": SEED,
            "regime_a_openings": "startpos",
            "regime_a_explore_plies": 6,
            "regime_b_openings": "engine/data/openings/balanced-200.epd",
            "regime_b_explore_plies": 0,
        },
        "elapsed_s": round(time.time() - t_start, 2),
        "universes": results,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    write_markdown(payload, out_md)
    print(f"Wrote {out_json} and {out_md} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
