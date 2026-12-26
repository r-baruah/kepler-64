#!/usr/bin/env python3
"""Equal-time speed-of-light match: Short Light (c = 1) vs. Home (c = 2) (F50).

Plays paired equal-time games (balanced openings from balanced-200.epd x both
colors) at `movetime 50` ms/move, Hash 16 MB per engine, 4 parallel workers.
Default is 200 games (100 pairs) to meet the 200-game Elo interval gate.

Writes engine/results/clock-c1-vs-c2.json and engine/results/clock-c1-vs-c2.md.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behavior import FenState, is_in_check, resolve_kepler_bin  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
KEPLER_UCI = resolve_kepler_bin(REPO)
OPENINGS = REPO / "engine" / "data" / "openings" / "balanced-200.epd"
C1_GEN = REPO / "engine" / "data" / "ablations" / "gen004-c1.json"
C2_GEN = REPO / "engine" / "data" / "generations" / "gen-004.json"

DEFAULT_GAMES = 200
MOVETIME_MS = 50
HASH_MB = 16
WORKERS = 4
MAX_PLIES = 200
RESIGN_CP = 1200
RESIGN_PLIES = 6


class UciEngine:
    def __init__(self, gen_path: Path, hash_mb: int = HASH_MB) -> None:
        self.proc = subprocess.Popen(
            [str(KEPLER_UCI)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        self._read_until("uciok")
        self._send(f"setoption name Generation value {gen_path}")
        self._send(f"setoption name Hash value {hash_mb}")
        self._send("isready")
        self._read_until("readyok")

    def _send(self, cmd: str) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _read_until(self, pref: str) -> list[str]:
        assert self.proc.stdout
        out = []
        for line in self.proc.stdout:
            s = line.strip()
            out.append(s)
            if s.startswith(pref):
                break
        return out

    def new_game(self) -> None:
        self._send("ucinewgame")
        self._send("isready")
        self._read_until("readyok")

    def go(self, fen: str, movetime_ms: int) -> tuple[str | None, int | None, int | None, int | None, int | None]:
        self._send(f"position fen {fen}")
        self._send(f"go movetime {movetime_ms}")
        depth = nps = nodes = None
        score_cp: int | None = None
        bm = None
        for line in self._read_until("bestmove"):
            if line.startswith("info "):
                toks = line.split()
                if "depth" in toks:
                    try:
                        depth = int(toks[toks.index("depth") + 1])
                    except (ValueError, IndexError):
                        pass
                if "nodes" in toks:
                    try:
                        nodes = int(toks[toks.index("nodes") + 1])
                    except (ValueError, IndexError):
                        pass
                if "nps" in toks:
                    try:
                        nps = int(toks[toks.index("nps") + 1])
                    except (ValueError, IndexError):
                        pass
                if "score" in toks:
                    try:
                        i = toks.index("score")
                        score_kind = toks[i + 1]
                        val = int(toks[i + 2])
                        if score_kind == "cp":
                            score_cp = val
                        elif score_kind == "mate":
                            score_cp = 10000 if val > 0 else -10000
                    except (ValueError, IndexError):
                        pass
            elif line.startswith("bestmove "):
                parts = line.split()
                bm = parts[1] if len(parts) >= 2 else "0000"
        if bm in ("0000", "(none)", None):
            return None, depth, nodes, nps, score_cp
        return bm, depth, nodes, nps, score_cp

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def is_insufficient_material(board: list[list[str | None]]) -> bool:
    minors: list[tuple[str, int, int]] = []
    for r in range(8):
        for f in range(8):
            p = board[r][f]
            if p is None or p.upper() == "K":
                continue
            if p.upper() in ("P", "R", "Q"):
                return False
            minors.append((p, r, f))
    if not minors:
        return True
    if len(minors) == 1:
        return True
    if len(minors) == 2:
        (p1, r1, f1), (p2, r2, f2) = minors
        # Same-color KB vs KB cannot force checkmate.
        if {p1, p2} == {"B", "b"} and (r1 + f1) % 2 == (r2 + f2) % 2:
            return True
    return False


def play_pair(
    worker_id: int,
    fen_list: list[tuple[int, str]],
    movetime_ms: int,
    hash_mb: int,
    max_plies: int,
    resign_cp: int,
    resign_plies: int,
) -> dict:
    c1 = UciEngine(C1_GEN, hash_mb=hash_mb)
    c2 = UciEngine(C2_GEN, hash_mb=hash_mb)
    w = d = l = 0
    reasons: Counter[str] = Counter()
    c1_depths: list[int] = []
    c2_depths: list[int] = []
    c1_nps: list[int] = []
    c2_nps: list[int] = []
    total_plies = 0

    try:
        for _, fen in fen_list:
            for c1_is_white in (True, False):
                c1.new_game()
                c2.new_game()
                state = FenState.from_fen(fen)
                seen = Counter()
                seen[state.rep_key()] = 1
                resign_streak = 0
                resign_leader: str | None = None
                outcome = 0.5
                reason = "ply_cap"

                for _ply in range(1, max_plies + 1):
                    c1_turn = (state.side == "w") == c1_is_white
                    eng = c1 if c1_turn else c2
                    bm, dep, _nodes, nps, cp_val = eng.go(state.to_fen(), movetime_ms)
                    if dep is not None:
                        (c1_depths if c1_turn else c2_depths).append(dep)
                    if nps is not None:
                        (c1_nps if c1_turn else c2_nps).append(nps)

                    if bm is None:
                        if is_in_check(state.board, state.side):
                            outcome = 0.0 if c1_turn else 1.0
                            reason = "checkmate"
                        else:
                            outcome = 0.5
                            reason = "stalemate"
                        break

                    # Track adjudication by engine's own score
                    if cp_val is not None:
                        if cp_val >= resign_cp:
                            leader = state.side
                            if leader == resign_leader:
                                resign_streak += 1
                            else:
                                resign_leader = leader
                                resign_streak = 1
                        elif cp_val <= -resign_cp:
                            leader = "b" if state.side == "w" else "w"
                            if leader == resign_leader:
                                resign_streak += 1
                            else:
                                resign_leader = leader
                                resign_streak = 1
                        else:
                            resign_leader = None
                            resign_streak = 0

                    state.push_uci(bm)
                    total_plies += 1

                    if resign_streak >= resign_plies and resign_leader is not None:
                        c1_won = (resign_leader == "w") == c1_is_white
                        outcome = 1.0 if c1_won else 0.0
                        reason = "adjudicated"
                        break

                    key = state.rep_key()
                    seen[key] += 1
                    if seen[key] >= 3:
                        outcome = 0.5
                        reason = "threefold"
                        break
                    if state.halfmove >= 100:
                        outcome = 0.5
                        reason = "fifty_move"
                        break
                    if is_insufficient_material(state.board):
                        outcome = 0.5
                        reason = "insufficient_material"
                        break

                if outcome == 1.0:
                    w += 1
                elif outcome == 0.0:
                    l += 1
                else:
                    d += 1
                reasons[reason] += 1
    finally:
        c1.close()
        c2.close()

    return {
        "worker": worker_id,
        "w": w, "d": d, "l": l,
        "reasons": dict(reasons),
        "c1_depths": c1_depths,
        "c2_depths": c2_depths,
        "c1_nps": c1_nps,
        "c2_nps": c2_nps,
        "total_plies": total_plies,
    }


def elo_from_wdl(w: int, d: int, l: int) -> tuple[float, float, float]:
    n = w + d + l
    p = (w + 0.5 * d) / n
    p_c = min(max(p, 1e-6), 1.0 - 1e-6)
    elo = -400.0 * math.log10(1.0 / p_c - 1.0)
    z = 1.959964
    var = (w * (1.0 - p) ** 2 + d * (0.5 - p) ** 2 + l * (0.0 - p) ** 2) / n
    se = math.sqrt(var / n)
    lo_p = min(max(p - z * se, 1e-6), 1.0 - 1e-6)
    hi_p = min(max(p + z * se, 1e-6), 1.0 - 1e-6)
    return (
        round(elo, 1),
        round(-400.0 * math.log10(1.0 / lo_p - 1.0), 1),
        round(-400.0 * math.log10(1.0 / hi_p - 1.0), 1),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Equal-time match: Short Light (c=1) vs. Home (c=2).")
    ap.add_argument("--games", type=int, default=DEFAULT_GAMES, help="Total games (even, >= 200 for Elo gate)")
    ap.add_argument("--movetime", type=int, default=MOVETIME_MS, help="Milliseconds per move")
    ap.add_argument("--hash", type=int, default=HASH_MB, help="Hash MB per engine")
    ap.add_argument("--workers", type=int, default=WORKERS, help="Parallel worker pairs")
    ap.add_argument("--max-plies", type=int, default=MAX_PLIES, help="Ply cap per game")
    ap.add_argument("--resign-cp", type=int, default=RESIGN_CP, help="Adjudication threshold (cp)")
    ap.add_argument("--resign-plies", type=int, default=RESIGN_PLIES, help="Consecutive plies above threshold")
    ap.add_argument("--out-prefix", type=Path, default=REPO / "engine" / "results" / "clock-c1-vs-c2")
    args = ap.parse_args()

    if args.games < 2 or args.games % 2 != 0:
        raise SystemExit("--games must be an even integer >= 2")
    if args.games < 200:
        print(
            f"Warning: --games {args.games} < 200; Elo interval is unreliable below 200 games "
            "(docs/v1/04_TRAINING_AND_GATES.md).",
            file=sys.stderr,
        )

    pairs = args.games // 2
    t0 = time.time()
    fens = []
    for line in OPENINGS.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        fens.append(s.split(";")[0].strip())
    if pairs > len(fens):
        raise SystemExit(f"Requested {pairs} pairs, but {OPENINGS} only has {len(fens)} openings")
    chosen = list(enumerate(fens[:pairs]))

    buckets: list[list[tuple[int, str]]] = [[] for _ in range(args.workers)]
    for i, item in enumerate(chosen):
        buckets[i % args.workers].append(item)

    w = d = l = 0
    reasons: Counter[str] = Counter()
    c1_depths: list[int] = []
    c2_depths: list[int] = []
    c1_nps: list[int] = []
    c2_nps: list[int] = []
    total_plies = 0

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                play_pair,
                i,
                b,
                args.movetime,
                args.hash,
                args.max_plies,
                args.resign_cp,
                args.resign_plies,
            )
            for i, b in enumerate(buckets)
            if b
        ]
        for fut in as_completed(futs):
            res = fut.result()
            w += res["w"]
            d += res["d"]
            l += res["l"]
            reasons.update(res["reasons"])
            c1_depths.extend(res["c1_depths"])
            c2_depths.extend(res["c2_depths"])
            c1_nps.extend(res["c1_nps"])
            c2_nps.extend(res["c2_nps"])
            total_plies += res["total_plies"]
            print(f"  worker {res['worker']} done: +{res['w']} ={res['d']} -{res['l']}", flush=True)

    n = w + d + l
    score_pct = round(100.0 * (w + 0.5 * d) / n, 1)
    elo, elo_lo, elo_hi = elo_from_wdl(w, d, l)
    reliable = n >= 200
    c1_mean_d = round(sum(c1_depths) / len(c1_depths), 2) if c1_depths else 0.0
    c2_mean_d = round(sum(c2_depths) / len(c2_depths), 2) if c2_depths else 0.0
    c1_mean_nps = round(sum(c1_nps) / len(c1_nps)) if c1_nps else 0
    c2_mean_nps = round(sum(c2_nps) / len(c2_nps)) if c2_nps else 0

    payload = {
        "kind": "clock-c1-vs-c2",
        "created": time.strftime("%Y-%m-%d"),
        "setup": {
            "games": n,
            "pairs": pairs,
            "movetime_ms": args.movetime,
            "hash_mb": args.hash,
            "workers": args.workers,
            "max_plies": args.max_plies,
            "resign_cp": args.resign_cp,
            "resign_plies": args.resign_plies,
            "openings": "engine/data/openings/balanced-200.epd",
            "deterministic": False,
        },
        "result_c1_view": {
            "w": w, "d": d, "l": l,
            "score_pct": score_pct,
            "elo": elo,
            "elo_lo95": elo_lo,
            "elo_hi95": elo_hi,
            "reliable": reliable,
        },
        "speed_stats": {
            "c1_mean_depth": c1_mean_d,
            "c2_mean_depth": c2_mean_d,
            "c1_mean_nps": c1_mean_nps,
            "c2_mean_nps": c2_mean_nps,
            "c1_moves": len(c1_depths),
            "c2_moves": len(c2_depths),
            "mean_plies": round(total_plies / n, 1),
        },
        "reasons": dict(reasons),
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_json = args.out_prefix.with_suffix(".json")
    out_md = args.out_prefix.with_suffix(".md")
    out_json.write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# Equal-Time Speed-of-Light Match: `c = 1` vs. `c = 2`",
        "",
        f"Plays `{n}` equal-time games (`{pairs}` openings × both colors from `balanced-200.epd`) "
        f"at **`movetime {args.movetime} ms`**, Hash `{args.hash} MB`, `{args.workers}` parallel workers. "
        f"Score is from **Short Light (`c = 1`)**'s point of view against **Home (`c = 2`)**.",
        "",
        "## Result",
        "",
        f"- **W / D / L (`c = 1` view):** `{w} / {d} / {l}` (**{score_pct}%**)",
        f"- **Elo diff (`c = 1` minus `c = 2`):** **`{elo:+.1f}`** `[{elo_lo:+.1f}, {elo_hi:+.1f}]`"
        + ("" if reliable else " _(unreliable: < 200 games)_"),
        f"- **Mean game length:** `{payload['speed_stats']['mean_plies']}` plies",
        f"- **Terminations:** " + ", ".join(f"{k}: {v}" for k, v in sorted(reasons.items())),
        "",
        "## Speed & search depth comparison",
        "",
        "| Universe | Light speed | Mean depth | Mean nodes/s | Moves measured |",
        "|---|---:|---:|---:|---:|",
        f"| Short Light | `c = 1` | `{c1_mean_d}` | `{c1_mean_nps:,}` | `{len(c1_depths)}` |",
        f"| Home (Gen 4) | `c = 2` | `{c2_mean_d}` | `{c2_mean_nps:,}` | `{len(c2_depths)}` |",
        "",
        f"Total elapsed: {payload['elapsed_s']:.1f}s (`scripts/audit/clock_c1_vs_c2.py`).",
    ]
    out_md.write_text("\n".join(lines) + "\n")
    print(f"RESULT (c=1 view): {w}W/{d}D/{l}L ({score_pct}%, Elo {elo:+.1f} [{elo_lo:+.1f}, {elo_hi:+.1f}])")
    print(f"SPEED: c=1 d={c1_mean_d} nps={c1_mean_nps:,} | c=2 d={c2_mean_d} nps={c2_mean_nps:,}")
    print(f"Wrote {out_json} and {out_md} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
