#!/usr/bin/env python3
"""Phase-by-phase Stockfish gap audit for Kepler-64.

Evaluates moves played by Home (Gen 4) and Material only against Stockfish
(depth 10) across 30 distinct balanced games each (depth 4, zero jitter),
evaluating both sides up to ply 80 via same-depth `searchmoves` at the root.
Splits centipawn loss (CPL) by game phase (early, middlegame, endgame) and
move type (tactical vs. quiet), reporting both clamped (±1000 cp) and raw CPL.

Zero external Python dependencies (stdlib only).
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behavior import apply_uci, parse_fen_board, resolve_kepler_train_bin  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
KEPLER_TRAIN = resolve_kepler_train_bin(REPO)
OPENINGS_200 = REPO / "engine" / "data" / "openings" / "balanced-200.epd"

DEFAULT_SF = Path.home() / ".local" / "opt" / "stockfish" / "stockfish-linux-x86-64-universal"
SF_BIN = Path(os.environ.get("KEPLER_STOCKFISH") or str(DEFAULT_SF))

UNIVERSES = [
    ("home", "Home (Gen 4)", "engine/data/generations/gen-004.json"),
    ("material", "Material only", "engine/data/ablations/gen001-material-only.json"),
]

GAMES = 30
KEPLER_DEPTH = 4
MAX_PLIES = 100
SAMPLE_MAX_PLY = 80
SF_DEPTH = 10
SF_THREADS = 4
SF_HASH = 64
SEED = 20261221
THREADS = 6
MATE_CP = 1000
RAW_MATE_CP = 10000


class UciEngine:
    def __init__(self, path: Path, threads: int, hash_mb: int) -> None:
        self.proc = subprocess.Popen(
            [str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin and self.proc.stdout
        self.name = "Stockfish (local UCI)"
        self._send("uci")
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish exited during uci handshake")
            line = line.strip()
            if line.startswith("id name "):
                self.name = line[len("id name "):].strip()
            elif line == "uciok":
                break
        self._send(f"setoption name Threads value {threads}")
        self._send(f"setoption name Hash value {hash_mb}")
        self._send("isready")
        while self.proc.stdout.readline().strip() != "readyok":
            pass

    def _send(self, cmd: str) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def eval_position(
        self,
        fen: str,
        moves: list[str],
        depth: int,
        searchmoves: list[str] | None = None,
    ) -> tuple[int, int, str | None]:
        pos_cmd = f"position fen {fen}"
        if moves:
            pos_cmd += " moves " + " ".join(moves)
        self._send(pos_cmd)
        go_cmd = f"go depth {depth}"
        if searchmoves:
            go_cmd += " searchmoves " + " ".join(searchmoves)
        self._send(go_cmd)

        last_raw: int | None = None
        last_clamped: int | None = None
        exact_raw: int | None = None
        exact_clamped: int | None = None
        bestmove: str | None = None
        assert self.proc.stdout
        while True:
            line = self.proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            if line.startswith("info ") and " score " in line:
                toks = line.split()
                try:
                    idx = toks.index("score")
                    kind, val = toks[idx + 1], int(toks[idx + 2])
                    if kind == "cp":
                        raw = val
                        clamped = max(-MATE_CP, min(MATE_CP, val))
                    elif kind == "mate":
                        raw = RAW_MATE_CP if val > 0 else (-RAW_MATE_CP if val < 0 else 0)
                        clamped = MATE_CP if val > 0 else (-MATE_CP if val < 0 else 0)
                    else:
                        continue
                    last_raw, last_clamped = raw, clamped
                    if "upperbound" not in toks and "lowerbound" not in toks:
                        exact_raw, exact_clamped = raw, clamped
                except (ValueError, IndexError):
                    pass
            elif line.startswith("bestmove "):
                parts = line.split()
                if len(parts) >= 2 and parts[1] != "(none)":
                    bestmove = parts[1]
                break
        raw_out = exact_raw if exact_raw is not None else (0 if last_raw is None else last_raw)
        clamped_out = exact_clamped if exact_clamped is not None else (0 if last_clamped is None else last_clamped)
        return raw_out, clamped_out, bestmove

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def count_pieces(board: list[list[str | None]]) -> int:
    return sum(1 for r in range(8) for f in range(8) if board[r][f] is not None)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {
            "n_plies": 0,
            "mean_cpl": 0.0,
            "median_cpl": 0.0,
            "raw_mean_cpl": 0.0,
            "raw_median_cpl": 0.0,
            "exact_sf_match_pct": 0.0,
            "good_move_pct": 0.0,
            "blunder_pct": 0.0,
        }
    cpls = [r["cpl"] for r in rows]
    raw_cpls = [r["raw_cpl"] for r in rows]
    return {
        "n_plies": n,
        "mean_cpl": round(sum(cpls) / n, 1),
        "median_cpl": round(float(statistics.median(cpls)), 1),
        "raw_mean_cpl": round(sum(raw_cpls) / n, 1),
        "raw_median_cpl": round(float(statistics.median(raw_cpls)), 1),
        "exact_sf_match_pct": round(100.0 * sum(1 for r in rows if r["exact_match"]) / n, 1),
        "good_move_pct": round(100.0 * sum(1 for c in cpls if c <= 30) / n, 1),
        "blunder_pct": round(100.0 * sum(1 for c in cpls if c >= 200) / n, 1),
    }


def run_selfplay(gen_path: Path, out_path: Path) -> float:
    # selfplay assigns `openings[(off + i // 2) % len]`, so with explore_plies=0
    # each consecutive pair (2k, 2k+1) is identical; request 2*GAMES and keep
    # one unique game per opening.
    cmd = [
        str(KEPLER_TRAIN),
        "selfplay",
        "--gen", str(gen_path),
        "--openings", str(OPENINGS_200),
        "--games", str(GAMES * 2),
        "--depth", str(KEPLER_DEPTH),
        "--threads", str(THREADS),
        "--max-plies", str(MAX_PLIES),
        "--explore-plies", "0",
        "--seed", str(SEED),
        "--out", str(out_path),
    ]
    t0 = time.time()
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return time.time() - t0


def load_unique_games(jsonl_path: Path) -> list[dict]:
    seen: set[tuple[str, tuple[str, ...]]] = set()
    unique: list[dict] = []
    for line in jsonl_path.read_text().splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        key = (g["fen"], tuple(g["moves"]))
        if key not in seen:
            seen.add(key)
            unique.append(g)
            if len(unique) >= GAMES:
                break
    return unique


def evaluate_games(sf: UciEngine, jsonl_path: Path) -> tuple[dict, float]:
    t0 = time.time()
    games = load_unique_games(jsonl_path)
    rows: list[dict] = []

    for g_idx, g in enumerate(games, start=1):
        fen = g["fen"]
        moves: list[str] = g["moves"]
        board = parse_fen_board(fen)
        limit = min(len(moves), SAMPLE_MAX_PLY)

        for ply_idx in range(1, limit + 1):
            uci = moves[ply_idx - 1]
            n_pieces_before = count_pieces(board)
            info = apply_uci(board, uci)

            prefix = moves[: ply_idx - 1]
            s_best_raw, s_best_clamped, best_move = sf.eval_position(fen, prefix, SF_DEPTH)
            if best_move == uci:
                cpl = 0
                raw_cpl = 0
                exact = True
            else:
                s_played_raw, s_played_clamped, _ = sf.eval_position(
                    fen, prefix, SF_DEPTH, searchmoves=[uci]
                )
                cpl = min(MATE_CP, max(0, s_best_clamped - s_played_clamped))
                raw_cpl = max(0, s_best_raw - s_played_raw)
                exact = False

            if n_pieces_before <= 12 or ply_idx >= 47:
                phase = "late"
            elif ply_idx <= 16:
                phase = "early"
            else:
                phase = "middle"

            is_tactical = (info["captured"] is not None) or (len(uci) == 5)
            move_type = "tactical" if is_tactical else "quiet"

            rows.append({
                "cpl": cpl,
                "raw_cpl": raw_cpl,
                "exact_match": exact,
                "phase": phase,
                "move_type": move_type,
            })

        if g_idx % 10 == 0 or g_idx == len(games):
            print(f"  evaluated {g_idx}/{len(games)} games ({len(rows)} plies, {time.time() - t0:.1f}s)", flush=True)

    result = {
        "games": len(games),
        "overall": summarize(rows),
        "by_phase": {
            ph: summarize([r for r in rows if r["phase"] == ph])
            for ph in ("early", "middle", "late")
        },
        "by_move_type": {
            mt: summarize([r for r in rows if r["move_type"] == mt])
            for mt in ("tactical", "quiet")
        },
    }
    return result, time.time() - t0


def write_markdown(data: dict, out_md: Path) -> None:
    lines: list[str] = []
    s = data["setup"]
    lines.append("# Phase-by-Phase Stockfish Gap Audit")
    lines.append("")
    lines.append(
        f"Compares `{s['games_per_universe']}` distinct balanced games per universe "
        f"(Kepler depth {s['kepler_depth']}, zero jitter, `balanced-200.epd`, seed `{s['seed']}`) "
        f"against **{s['referee']}** at depth {s['sf_depth']}, evaluating every ply up to ply {s['sample_max_ply']}."
    )
    lines.append("")
    lines.append("Phases: **early** = plies 1–16 after opening; **middle** = plies 17–46; **late** = ply 47+ or ≤ 12 pieces on the board. "
                 "Move types: **tactical** = capture or promotion; **quiet** = all other moves. Clamped CPL caps scores at ±1000 cp; raw CPL uses unclamped cp (mate ±10000 cp).")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| Universe | Plies | Mean CPL (raw) | Median CPL (raw) | Exact SF match | Good (≤30 cp) | Blunder (≥200 cp) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for u in data["universes"]:
        o = u["overall"]
        lines.append(
            f"| {u['name']} | {o['n_plies']} | {o['mean_cpl']:.1f} ({o['raw_mean_cpl']:.1f}) | "
            f"{o['median_cpl']:.1f} ({o['raw_median_cpl']:.1f}) | "
            f"{o['exact_sf_match_pct']:.1f}% | {o['good_move_pct']:.1f}% | {o['blunder_pct']:.1f}% |"
        )
    lines.append("")
    lines.append("## By game phase")
    lines.append("")
    lines.append("| Universe | Phase | Plies | Mean CPL (raw) | Median CPL (raw) | Exact SF match | Good (≤30 cp) | Blunder (≥200 cp) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for u in data["universes"]:
        for ph in ("early", "middle", "late"):
            d = u["by_phase"][ph]
            lines.append(
                f"| {u['name']} | {ph} | {d['n_plies']} | {d['mean_cpl']:.1f} ({d['raw_mean_cpl']:.1f}) | "
                f"{d['median_cpl']:.1f} ({d['raw_median_cpl']:.1f}) | "
                f"{d['exact_sf_match_pct']:.1f}% | {d['good_move_pct']:.1f}% | {d['blunder_pct']:.1f}% |"
            )
    lines.append("")
    lines.append("## By move type (tactical vs. quiet)")
    lines.append("")
    lines.append("| Universe | Type | Plies | Mean CPL (raw) | Median CPL (raw) | Exact SF match | Good (≤30 cp) | Blunder (≥200 cp) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for u in data["universes"]:
        for mt in ("tactical", "quiet"):
            d = u["by_move_type"][mt]
            lines.append(
                f"| {u['name']} | {mt} | {d['n_plies']} | {d['mean_cpl']:.1f} ({d['raw_mean_cpl']:.1f}) | "
                f"{d['median_cpl']:.1f} ({d['raw_median_cpl']:.1f}) | "
                f"{d['exact_sf_match_pct']:.1f}% | {d['good_move_pct']:.1f}% | {d['blunder_pct']:.1f}% |"
            )
    lines.append("")
    lines.append(f"Total elapsed: {data['elapsed_s']:.1f}s (`scripts/audit/phase_gap_audit.py`).")
    out_md.write_text("\n".join(lines) + "\n")


def main() -> None:
    if not SF_BIN.exists():
        raise SystemExit(f"Stockfish binary not found at {SF_BIN}; set KEPLER_STOCKFISH")

    t_start = time.time()
    out_json = REPO / "engine" / "results" / "phase-gap-audit.json"
    out_md = REPO / "engine" / "results" / "phase-gap-audit.md"

    sf = UciEngine(SF_BIN, threads=SF_THREADS, hash_mb=SF_HASH)
    print(f"Referee: {sf.name} (depth {SF_DEPTH}, {SF_THREADS} threads, {SF_HASH} MB hash)", flush=True)

    results = []
    try:
        with tempfile.TemporaryDirectory(prefix="kepler_phase_gap_") as td:
            tmp_dir = Path(td)
            for slug, name, rel_gen in UNIVERSES:
                gen_path = REPO / rel_gen
                jsonl = tmp_dir / f"{slug}.jsonl"
                print(f"[{name}] generating {GAMES} unique games at depth {KEPLER_DEPTH}...", flush=True)
                sp_dt = run_selfplay(gen_path, jsonl)
                print(f"[{name}] generated in {sp_dt:.1f}s; scoring with Stockfish...", flush=True)
                stats, sf_dt = evaluate_games(sf, jsonl)
                print(
                    f"[{name}] done in {sf_dt:.1f}s | overall mean_cpl={stats['overall']['mean_cpl']} "
                    f"(raw {stats['overall']['raw_mean_cpl']}) med={stats['overall']['median_cpl']} "
                    f"match={stats['overall']['exact_sf_match_pct']}% blunder={stats['overall']['blunder_pct']}%",
                    flush=True,
                )
                results.append({
                    "slug": slug,
                    "name": name,
                    "gen_file": rel_gen,
                    "selfplay_s": round(sp_dt, 2),
                    "eval_s": round(sf_dt, 2),
                    **stats,
                })
    finally:
        sf.close()

    payload = {
        "kind": "phase-gap-audit",
        "created": time.strftime("%Y-%m-%d"),
        "setup": {
            "referee": sf.name,
            "sf_depth": SF_DEPTH,
            "sf_threads": SF_THREADS,
            "sf_hash_mb": SF_HASH,
            "mate_clamp_cp": MATE_CP,
            "raw_mate_cp": RAW_MATE_CP,
            "games_per_universe": GAMES,
            "kepler_depth": KEPLER_DEPTH,
            "max_plies": MAX_PLIES,
            "sample_max_ply": SAMPLE_MAX_PLY,
            "sample_stride": 1,
            "openings": "engine/data/openings/balanced-200.epd",
            "seed": SEED,
        },
        "elapsed_s": round(time.time() - t_start, 2),
        "universes": results,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    write_markdown(payload, out_md)
    print(f"Wrote {out_json} and {out_md} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
