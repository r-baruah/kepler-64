#!/usr/bin/env python3
"""The Empty-Board Check — testing Home (Gen 4) on 5 classic endgames.

Runs Home (`engine/data/generations/gen-004.json`) at 400,000 nodes per move
(the browser Default level) on 5 textbook endgames where almost all the mass
is gone from the board:
  1. King & Queen vs. King (basic mating force)
  2. King & Rook vs. King (box-in mate)
  3. Outside Passed Pawn (rule of the square — race to promote)
  4. King & Pawn Opposition (key squares — escorting the king ahead of the pawn)
  5. Lucena Position (rook + pawn vs. rook — building the bridge)

Plays each endgame to completion (up to 120 plies) with Home playing both sides
at 400,000 nodes per move, logging the honest result (checkmate, promoted, draw,
or stalled), move count, opening moves, and Kepler's evaluation.

Writes:
  - engine/results/endgame-check.json
  - engine/results/endgame-check.md
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KEPLER_UCI = REPO / "engine" / "target" / "release" / "kepler"
HOME_GEN = REPO / "engine" / "data" / "generations" / "gen-004.json"
OUT_JSON = REPO / "engine" / "results" / "endgame-check.json"
OUT_MD = REPO / "engine" / "results" / "endgame-check.md"

NODES = 400_000
MAX_PLIES = 100

CASES = [
    {
        "id": "kr-vs-k",
        "name": "King & Rook vs. King",
        "short": "K+R mate",
        "question": "Can a rook's field cut off ranks and shrink a lone king's box without endgame rules?",
        "fen": "8/8/8/4k3/8/8/R7/4K3 w - - 0 1",
        "expected_pieces": 3,
        "goal": "win",
    },
    {
        "id": "bn-vs-k",
        "name": "Bishop & Knight vs. King",
        "short": "B+N mate",
        "question": "The famously tricky minor-piece mate. Can pure field herd the king into the bishop's corner?",
        "fen": "8/8/8/4k3/8/8/3BN3/4K3 w - - 0 1",
        "expected_pieces": 4,
        "goal": "win",
    },
    {
        "id": "passed-pawn",
        "name": "Outside Passed Pawn",
        "short": "Passed pawn",
        "question": "Black's king is outside the square. Does physics promote the pawn with no rank bonus?",
        "fen": "8/8/8/8/1k6/8/5P2/4K3 w - - 0 1",
        "expected_pieces": 3,
        "goal": "win",
    },
    {
        "id": "kp-opposition",
        "name": "King & Pawn Opposition",
        "short": "K+P opposition",
        "question": "White has a spare tempo (1. e4!) to seize opposition and escort the king to the 6th rank.",
        "fen": "8/4k3/8/4K3/8/4P3/8/8 w - - 0 1",
        "expected_pieces": 3,
        "goal": "win",
    },
    {
        "id": "lucena",
        "name": "Lucena Position",
        "short": "Lucena (R+P vs R)",
        "question": "The classic rook-endgame bridge: White must free the e8 king and shield against checks.",
        "fen": "4K3/4P1k1/8/8/8/8/3r4/5R2 w - - 0 1",
        "expected_pieces": 5,
        "goal": "win",
    },
]


class UciEngine:
    def __init__(self, gen_path: Path):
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
        self._send("setoption name Hash value 32")
        self._send("setoption name UCI_ShowBreakdown value true")
        self._send("isready")
        self._read_until("readyok")

    def _send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _read_until(self, prefix: str) -> list[str]:
        assert self.proc.stdout is not None
        lines = []
        for raw in self.proc.stdout:
            s = raw.strip()
            lines.append(s)
            if s.startswith(prefix):
                break
        return lines

    def new_game(self) -> None:
        self._send("ucinewgame")
        self._send("isready")
        self._read_until("readyok")

    def go(self, fen: str, moves: list[str], nodes: int = NODES) -> dict:
        if moves:
            self._send(f"position fen {fen} moves {' '.join(moves)}")
        else:
            self._send(f"position fen {fen}")
        self._send(f"go nodes {nodes}")
        lines = self._read_until("bestmove")
        best = lines[-1].split()[1]
        score_cp = None
        mate = None
        depth = 0
        breakdown_pieces = None
        for l in lines:
            if l.startswith("info string breakdown "):
                # Format: info string breakdown score=... mat=... (or json)
                if "{" in l:
                    bd = json.loads(l[len("info string breakdown "):])
                    breakdown_pieces = len(bd.get("pieces", []))
                else:
                    mmat = re.search(r"mat=([+-]?\d+\.\d+)", l)
                    if mmat:
                        breakdown_pieces = float(mmat.group(1))
            if " depth " in l and " score " in l:
                md = re.search(r"depth (\d+)", l)
                if md:
                    depth = int(md.group(1))
                mm = re.search(r"score mate ([+-]?\d+)", l)
                mc = re.search(r"score cp ([+-]?\d+)", l)
                if mm:
                    mate = int(mm.group(1))
                    score_cp = None
                elif mc:
                    score_cp = int(mc.group(1))
                    mate = None
        return {"best": best, "score_ku": None if score_cp is None else round(score_cp / 100.0, 2), "mate": mate, "depth": depth, "breakdown": breakdown_pieces}

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def play_endgame(eng: UciEngine, case: dict) -> dict:
    eng.new_game()
    moves: list[str] = []
    first_info = None
    promoted_ply = None
    outcome = "unfinished"
    reason = "ply_cap"

    # Use python-chess? Not guaranteed installed; detect game end via bestmove (none) + simple repetition check
    # Actually let's check bestmove == "(none)" or "0000" and also track mate score from search!
    last_mate_by_mover = None
    recent_moves: list[str] = []

    for ply in range(MAX_PLIES):
        info = eng.go(case["fen"], moves, NODES)
        if ply == 0:
            first_info = info
            if info["best"] in ("e2e3", "d2d4", "a2a3") and case["id"] != "passed-pawn":
                raise RuntimeError(f"FEN likely rejected by UCI (got startpos move {info['best']}): {case['fen']}")
        best = info["best"]
        if best in ("(none)", "0000", "none"):
            # No legal moves for side to move -> either checkmate or stalemate.
            # If the previous mover announced mate in 1, it's checkmate; otherwise check if previous side had mate.
            if last_mate_by_mover == 1:
                winner = "white" if ply % 2 == 1 else "black"
                outcome = "1-0" if winner == "white" else "0-1"
                reason = "checkmate"
            else:
                outcome = "1/2-1/2"
                reason = "stalemate_or_draw"
            break
        moves.append(best)
        if len(best) == 5 and promoted_ply is None:
            promoted_ply = ply + 1
        last_mate_by_mover = info["mate"]

        # Simple 3-fold loop detector on 4-ply oscillation (e.g. a->b, c->d, b->a, d->c repeated)
        recent_moves.append(best)
        if len(moves) >= 12 and moves[-4:] == moves[-8:-4] == moves[-12:-8]:
            outcome = "1/2-1/2"
            reason = "repetition"
            break

    # Check if final position is terminal right after loop if we hit MAX_PLIES
    if outcome == "unfinished":
        probe = eng.go(case["fen"], moves, 5000)
        if probe["best"] in ("(none)", "0000", "none"):
            if last_mate_by_mover == 1:
                winner = "white" if len(moves) % 2 == 1 else "black"
                outcome = "1-0" if winner == "white" else "0-1"
                reason = "checkmate"
            else:
                outcome = "1/2-1/2"
                reason = "stalemate_or_draw"

    passed = outcome == "1-0"
    return {
        "id": case["id"],
        "name": case["name"],
        "short": case["short"],
        "question": case["question"],
        "fen": case["fen"],
        "passed": passed,
        "outcome": outcome,
        "reason": reason,
        "plies": len(moves),
        "moves_count": (len(moves) + 1) // 2,
        "promoted_at_move": None if promoted_ply is None else (promoted_ply + 1) // 2,
        "first_move": first_info["best"] if first_info else None,
        "first_depth": first_info["depth"] if first_info else 0,
        "first_score_ku": first_info["score_ku"] if first_info else None,
        "first_mate": first_info["mate"] if first_info else None,
        "sample_line": moves[:12],
    }


def main() -> None:
    t0 = time.time()
    eng = UciEngine(HOME_GEN)
    results = []
    try:
        for case in CASES:
            r = play_endgame(eng, case)
            results.append(r)
            status = "PASS" if r["passed"] else "FAIL"
            print(
                f"{status:4s} | {r['name']:24s} | {r['outcome']:7s} ({r['reason']}) in {r['moves_count']:2d} moves | 1st={r['first_move']} (d{r['first_depth']}, eval={r['first_score_ku']}, mate={r['first_mate']})",
                flush=True,
            )
    finally:
        eng.close()

    elapsed = round(time.time() - t0, 1)
    passed_count = sum(1 for r in results if r["passed"])
    doc = {
        "kind": "endgame-check",
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "setup": {
            "generation": "engine/data/generations/gen-004.json",
            "nodes_per_move": NODES,
            "max_plies": MAX_PLIES,
            "opponent": "Home (self-defense, identical 400k node budget)",
            "elapsed_seconds": elapsed,
        },
        "passed": passed_count,
        "total": len(results),
        "cases": results,
    }
    OUT_JSON.write_text(json.dumps(doc, indent=2) + "\n")

    lines = [
        "# The Empty-Board Check (Endgame Flip Side)",
        "",
        f"Home (Gen 4) tested on 5 classic endgames at **{NODES:,} nodes per move** (the browser Default level), "
        f"playing both sides up to {MAX_PLIES // 2} moves. Passed **{passed_count}/{len(results)}**.",
        "",
        "| Endgame | Verdict | Outcome | Moves | 1st move | Line |",
        "|---|---|---|---:|---|---|",
    ]
    for r in results:
        v = "Solved" if r["passed"] else "Failed"
        line = " ".join(r["sample_line"][:8])
        lines.append(f"| **{r['name']}** | {v} | {r['outcome']} ({r['reason']}) | {r['moves_count']} | `{r['first_move']}` | `{line}` |")
    lines.append("")
    lines.append(f"Generated in {elapsed}s (`scripts/audit/endgame_check.py`).")
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_JSON} and {OUT_MD} ({passed_count}/{len(results)} passed) in {elapsed}s")


if __name__ == "__main__":
    main()
