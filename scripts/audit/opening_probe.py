#!/usr/bin/env python3
"""Opening probe: does Kepler's opening play come from physics or move order?

Queries the UCI binary (`engine/target/release/kepler`) across universes on:
  1. All 20 legal White first moves from startpos (pure static eval via
     `UCI_ShowBreakdown` — zero search, pure physics ordering).
  2. Depth-4 and Depth-6 deterministic search choices from startpos and after
     1.e4, 1.d4, 1.c4, 1.Nf3 across Home, Material-Only, Anti-Gravity,
     Equal Mass, Vacuum, Short-Sighted, and Roche.

Writes engine/results/opening-probe.json and engine/results/opening-probe.md.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behavior import resolve_kepler_bin  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
KEPLER_UCI = resolve_kepler_bin(REPO)
OUT_JSON = REPO / "engine" / "results" / "opening-probe.json"
OUT_MD = REPO / "engine" / "results" / "opening-probe.md"

WHITE_FIRST_MOVES = [
    "a2a3", "a2a4", "b2b3", "b2b4", "c2c3", "c2c4", "d2d3", "d2d4",
    "e2e3", "e2e4", "f2f3", "f2f4", "g2g3", "g2g4", "h2h3", "h2h4",
    "b1a3", "b1c3", "g1f3", "g1h3",
]

PROBES = [
    ("startpos", []),
    ("after 1.e4", ["e2e4"]),
    ("after 1.d4", ["d2d4"]),
    ("after 1.c4", ["c2c4"]),
    ("after 1.Nf3", ["g1f3"]),
]

UNIVERSES = [
    ("home", "Home (Gen 4)", "engine/data/generations/gen-004.json"),
    ("material", "Material only", "engine/data/ablations/gen001-material-only.json"),
    ("antigravity", "Anti-Gravity", "engine/data/ablations/gen004-antigravity.json"),
    ("equal-mass", "Equal Mass", "engine/data/ablations/gen004-equal-mass.json"),
    ("vacuum", "Vacuum (sigma=0)", "engine/data/ablations/gen004-vacuum.json"),
    ("short-light", "Short-Sighted (c=1)", "engine/data/ablations/gen004-c1.json"),
    ("roche", "Roche", "engine/data/ablations/gen004-strong-roche.json"),
]


class UciClient:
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

    def search(self, moves: list[str], depth: int | None = None, nodes: int | None = None) -> dict:
        if moves:
            self._send("position startpos moves " + " ".join(moves))
        else:
            self._send("position startpos")
        if nodes is not None:
            self._send(f"go nodes {nodes}")
        else:
            self._send(f"go depth {depth or 4}")
        lines = self._read_until("bestmove")
        best = lines[-1].split()[1]
        breakdown = {}
        score_cp = None
        for l in lines:
            if l.startswith("info string breakdown "):
                breakdown = json.loads(l[len("info string breakdown "):])
            m = re.search(r"score cp ([+-]?\d+)", l)
            if m:
                score_cp = int(m.group(1))
        return {"best": best, "score_ku": round(score_cp / 100.0, 2) if score_cp is not None else None, "breakdown": breakdown}

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def main() -> None:
    # 1. Pure static physics score of all 20 White first moves in Home (after the move, White POV)
    home_client = UciClient(REPO / "engine/data/generations/gen-004.json")
    first_move_scores = []
    for mv in WHITE_FIRST_MOVES:
        res = home_client.search([mv], nodes=1)
        bd = res["breakdown"]
        first_move_scores.append({
            "move": mv,
            "static_white_ku": bd.get("score_white", bd.get("total", 0.0)),
            "space_ku": bd.get("space", 0.0),
            "bind_ku": bd.get("bind", 0.0),
            "roche_ku": bd.get("roche", 0.0),
        })
    home_client.close()
    first_move_scores.sort(key=lambda x: x["static_white_ku"], reverse=True)

    # 2. Deterministic replies across universes at depth 4 and depth 6
    by_universe = []
    for slug, name, rel_gen in UNIVERSES:
        c = UciClient(REPO / rel_gen)
        replies = {}
        for pname, moves in PROBES:
            r4 = c.search(moves, depth=4)
            r6 = c.search(moves, depth=6)
            replies[pname] = {
                "d4_best": r4["best"],
                "d4_score_ku": r4["score_ku"],
                "d6_best": r6["best"],
                "d6_score_ku": r6["score_ku"],
            }
        c.close()
        by_universe.append({"slug": slug, "name": name, "gen_file": rel_gen, "replies": replies})

    payload = {
        "home_static_first_moves": first_move_scores,
        "universes": by_universe,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# Opening Probe: Physics vs. Move-Order Repertoire",
        "",
        "## 1. Pure Physics Ranking of All 20 White First Moves (Home, static eval, zero search)",
        "",
        "| Rank | Move | Static score (ku) | Held space (ku) | Binding (ku) |",
        "|---:|---|---:|---:|---:|",
    ]
    for i, m in enumerate(first_move_scores, 1):
        lines.append(f"| {i} | `{m['move']}` | {m['static_white_ku']:+.2f} | {m['space_ku']:+.2f} | {m['bind_ku']:+.2f} |")

    lines += [
        "",
        "## 2. Deterministic Search Choices Across Universes (depth 4 / depth 6)",
        "",
        "| Universe | startpos | after 1.e4 | after 1.d4 | after 1.c4 | after 1.Nf3 |",
        "|---|---|---|---|---|---|",
    ]
    for u in by_universe:
        cells = []
        for pname, _ in PROBES:
            r = u["replies"][pname]
            cells.append(f"`{r['d4_best']}` / `{r['d6_best']}`")
        lines.append(f"| {u['name']} | " + " | ".join(cells) + " |")
    lines.append("")
    OUT_MD.write_text("\n".join(lines))
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
