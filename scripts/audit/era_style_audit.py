#!/usr/bin/env python3
"""Romantic vs. Positional era agreement audit (F48).

Compares Home (Gen 4, depth 6), Material only (depth 6), and Stockfish 19
(depth 10) across 6 canonical human games:
  Romantic / Open Tactical (loaded from engine/results/replays/):
    - Opera Game (Morphy vs. Allies, 1858, 1-0)
    - Immortal Game (Anderssen vs. Kieseritzky, 1851, 1-0)
    - Game of the Century (Byrne vs. Fischer, 1956, 0-1)
  Positional / Prophylactic (Stockfish-verified UCI move lists):
    - Immortal Zugzwang (Saemisch vs. Nimzowitsch, 1923, 0-1)
    - Rubinstein vs. Salwe (Lodz, 1908, 1-0)
    - Karpov vs. Unzicker (Nice Olympiad, 1974, 1-0)

Writes engine/results/era-style-audit.json and engine/results/era-style-audit.md.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behavior import resolve_kepler_bin  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
KEPLER_UCI = resolve_kepler_bin(REPO)
REPLAYS = REPO / "engine" / "results" / "replays"
DEFAULT_SF = Path.home() / ".local" / "opt" / "stockfish" / "stockfish-linux-x86-64-universal"
SF_BIN = Path(os.environ.get("KEPLER_STOCKFISH") or str(DEFAULT_SF))

KEPLER_DEPTH = 6
SF_DEPTH = 10

POSITIONAL_UCI = {
    "zugzwang-1923": [
        "d2d4",
        "g8f6",
        "c2c4",
        "e7e6",
        "g1f3",
        "b7b6",
        "g2g3",
        "c8b7",
        "f1g2",
        "f8e7",
        "b1c3",
        "e8g8",
        "e1g1",
        "d7d5",
        "f3e5",
        "c7c6",
        "c4d5",
        "c6d5",
        "c1f4",
        "a7a6",
        "a1c1",
        "b6b5",
        "d1b3",
        "b8c6",
        "e5c6",
        "b7c6",
        "h2h3",
        "d8d7",
        "g1h2",
        "f6h5",
        "f4d2",
        "f7f5",
        "b3d1",
        "b5b4",
        "c3b1",
        "c6b5",
        "f1g1",
        "e7d6",
        "e2e4",
        "f5e4",
        "d1h5",
        "f8f2",
        "h5g5",
        "a8f8",
        "h2h1",
        "f8f5",
        "g5e3",
        "b5d3",
        "c1e1",
        "h7h6"
    ],
    "rubinstein-1908": [
        "d2d4",
        "d7d5",
        "c2c4",
        "e7e6",
        "b1c3",
        "c7c5",
        "c4d5",
        "e6d5",
        "g1f3",
        "g8f6",
        "g2g3",
        "b8c6",
        "f1g2",
        "c5d4",
        "f3d4",
        "d8b6",
        "d4c6",
        "b7c6",
        "e1g1",
        "f8e7",
        "c3a4",
        "b6b5",
        "c1e3",
        "e8g8",
        "a1c1",
        "c8g4",
        "f2f3",
        "g4e6",
        "e3c5",
        "f8e8",
        "f1f2",
        "f6d7",
        "c5e7",
        "e8e7",
        "d1d4",
        "e7e8",
        "g2f1",
        "e8c8",
        "e2e3",
        "b5b7",
        "a4c5",
        "d7c5",
        "c1c5",
        "c8c7",
        "f2c2",
        "b7b6",
        "b2b4",
        "a7a6",
        "c5a5",
        "a8b8",
        "a2a3",
        "c7a7",
        "c2c6",
        "b6c6",
        "d4a7",
        "b8a8",
        "a7c5",
        "c6b7",
        "g1f2",
        "h7h5",
        "f1e2",
        "g7g6",
        "c5d6",
        "b7c8",
        "a5c5",
        "c8b7",
        "h2h4",
        "a6a5",
        "c5c7",
        "b7b8",
        "b4b5",
        "a5a4",
        "b5b6",
        "a8a5",
        "b6b7"
    ],
    "karpov-1974": [
        "e2e4",
        "e7e5",
        "g1f3",
        "b8c6",
        "f1b5",
        "a7a6",
        "b5a4",
        "g8f6",
        "e1g1",
        "f8e7",
        "f1e1",
        "b7b5",
        "a4b3",
        "d7d6",
        "c2c3",
        "e8g8",
        "h2h3",
        "c6a5",
        "b3c2",
        "c7c5",
        "d2d4",
        "d8c7",
        "b1d2",
        "a5c6",
        "d4d5",
        "c6d8",
        "a2a4",
        "a8b8",
        "a4b5",
        "a6b5",
        "b2b4",
        "d8b7",
        "d2f1",
        "c8d7",
        "c1e3",
        "b8a8",
        "d1d2",
        "f8c8",
        "c2d3",
        "g7g6",
        "f1g3",
        "e7f8",
        "a1a2",
        "c5c4",
        "d3b1",
        "c7d8",
        "e3a7",
        "f6e8",
        "b1c2",
        "e8c7",
        "e1a1",
        "d8e7",
        "c2b1",
        "d7e8",
        "g3e2",
        "b7d8",
        "f3h2",
        "f8g7",
        "f2f4",
        "f7f6",
        "f4f5",
        "g6g5",
        "b1c2",
        "e8f7",
        "e2g3",
        "d8b7",
        "c2d1",
        "h7h6",
        "d1h5",
        "e7e8",
        "d2d1",
        "b7d8",
        "a2a3",
        "g8f8",
        "a1a2",
        "f8g8",
        "h2g4",
        "g8f8",
        "g4e3",
        "f8g8",
        "h5f7",
        "d8f7",
        "d1h5",
        "f7d8",
        "h5g6",
        "g8f8",
        "g3h5"
    ]
}

GAMES = [
    ("opera-1858", "Opera Game (Morphy, 1858)", "romantic", "w", "replay", "human-opera-game-1858-gen003-d4.json"),
    ("immortal-1851", "Immortal Game (Anderssen, 1851)", "romantic", "w", "replay", "human-immortal-game-1851-gen003-d4.json"),
    ("century-1956", "Game of the Century (Fischer, 1956)", "romantic", "b", "replay", "human-game-of-the-century-1956-gen003-d4.json"),
    ("zugzwang-1923", "Immortal Zugzwang (Nimzowitsch, 1923)", "positional", "b", "inline", "zugzwang-1923"),
    ("rubinstein-1908", "Rubinstein vs. Salwe (1908)", "positional", "w", "inline", "rubinstein-1908"),
    ("karpov-1974", "Karpov vs. Unzicker (1974)", "positional", "w", "inline", "karpov-1974"),
]


class UciClient:
    def __init__(self, binary: Path, extra_opts: list[str]) -> None:
        self.proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin and self.proc.stdout
        self.name = binary.name
        self._send("uci")
        for line in self.proc.stdout:
            s = line.strip()
            if s.startswith("id name "):
                self.name = s[8:].strip()
            elif s == "uciok":
                break
        for opt in extra_opts:
            self._send(opt)
        self._send("isready")
        for line in self.proc.stdout:
            if line.strip() == "readyok":
                break

    def _send(self, cmd: str) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def bestmove(self, moves: list[str], depth: int) -> str | None:
        pos = "position startpos" + (" moves " + " ".join(moves) if moves else "")
        self._send(pos)
        self._send(f"go depth {depth}")
        assert self.proc.stdout
        for line in self.proc.stdout:
            s = line.strip()
            if s.startswith("bestmove "):
                bm = s.split()[1]
                return None if bm in ("0000", "(none)") else bm
        return None

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def load_moves(src_kind: str, src_ref: str) -> list[str]:
    if src_kind == "replay":
        doc = json.loads((REPLAYS / src_ref).read_text())
        return [p["uci"] for p in doc["plies"]]
    return list(POSITIONAL_UCI[src_ref])


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 1) if den else 0.0


def main() -> None:
    if not SF_BIN.exists():
        raise SystemExit(f"Stockfish binary not found at {SF_BIN}; set KEPLER_STOCKFISH")

    t0 = time.time()
    home = UciClient(KEPLER_UCI, [
        f"setoption name Generation value {REPO / 'engine/data/generations/gen-004.json'}",
        "setoption name Hash value 32",
    ])
    mat = UciClient(KEPLER_UCI, [
        f"setoption name Generation value {REPO / 'engine/data/ablations/gen001-material-only.json'}",
        "setoption name Hash value 32",
    ])
    sf = UciClient(SF_BIN, [
        "setoption name Threads value 4",
        "setoption name Hash value 64",
    ])
    print(f"Engines: Home & Mat (d{KEPLER_DEPTH}), {sf.name} (d{SF_DEPTH})", flush=True)

    game_rows = []
    try:
        for slug, title, era, winner, src_kind, src_ref in GAMES:
            moves = load_moves(src_kind, src_ref)
            n = len(moves)
            w_total = 0
            h_all = m_all = s_all = 0
            h_win = m_win = s_win = 0
            h_eq_sf = m_eq_sf = 0
            for idx, actual in enumerate(moves):
                prefix = moves[:idx]
                side = "w" if idx % 2 == 0 else "b"
                is_win = (side == winner)
                if is_win:
                    w_total += 1
                hm = home.bestmove(prefix, KEPLER_DEPTH)
                mm = mat.bestmove(prefix, KEPLER_DEPTH)
                sm = sf.bestmove(prefix, SF_DEPTH)
                if hm == actual:
                    h_all += 1
                    if is_win: h_win += 1
                if mm == actual:
                    m_all += 1
                    if is_win: m_win += 1
                if sm == actual:
                    s_all += 1
                    if is_win: s_win += 1
                if hm == sm:
                    h_eq_sf += 1
                if mm == sm:
                    m_eq_sf += 1

            row = {
                "slug": slug,
                "title": title,
                "era": era,
                "winner": winner,
                "plies": n,
                "winner_plies": w_total,
                "home_match_all": h_all,
                "home_match_all_pct": pct(h_all, n),
                "home_match_win": h_win,
                "home_match_win_pct": pct(h_win, w_total),
                "mat_match_all": m_all,
                "mat_match_all_pct": pct(m_all, n),
                "mat_match_win": m_win,
                "mat_match_win_pct": pct(m_win, w_total),
                "sf_match_all": s_all,
                "sf_match_all_pct": pct(s_all, n),
                "sf_match_win": s_win,
                "sf_match_win_pct": pct(s_win, w_total),
                "home_eq_sf": h_eq_sf,
                "home_eq_sf_pct": pct(h_eq_sf, n),
                "mat_eq_sf": m_eq_sf,
                "mat_eq_sf_pct": pct(m_eq_sf, n),
            }
            game_rows.append(row)
            print(
                f"  {title:40s} | Home={row['home_match_all_pct']:4.1f}% (win {row['home_match_win_pct']:4.1f}%) | "
                f"Mat={row['mat_match_all_pct']:4.1f}% | SF={row['sf_match_all_pct']:4.1f}% | Home==SF={row['home_eq_sf_pct']:4.1f}%",
                flush=True,
            )
    finally:
        home.close()
        mat.close()
        sf.close()

    by_era = {}
    for era in ("romantic", "positional"):
        sub = [r for r in game_rows if r["era"] == era]
        p = sum(r["plies"] for r in sub)
        wp = sum(r["winner_plies"] for r in sub)
        by_era[era] = {
            "games": len(sub),
            "plies": p,
            "winner_plies": wp,
            "home_all_pct": pct(sum(r["home_match_all"] for r in sub), p),
            "home_win_pct": pct(sum(r["home_match_win"] for r in sub), wp),
            "mat_all_pct": pct(sum(r["mat_match_all"] for r in sub), p),
            "mat_win_pct": pct(sum(r["mat_match_win"] for r in sub), wp),
            "sf_all_pct": pct(sum(r["sf_match_all"] for r in sub), p),
            "sf_win_pct": pct(sum(r["sf_match_win"] for r in sub), wp),
            "home_eq_sf_pct": pct(sum(r["home_eq_sf"] for r in sub), p),
            "mat_eq_sf_pct": pct(sum(r["mat_eq_sf"] for r in sub), p),
        }

    payload = {
        "kind": "era-style-audit",
        "created": time.strftime("%Y-%m-%d"),
        "setup": {
            "kepler_depth": KEPLER_DEPTH,
            "sf_depth": SF_DEPTH,
            "referee": sf.name,
            "games": len(game_rows),
            "total_plies": sum(r["plies"] for r in game_rows),
        },
        "elapsed_s": round(time.time() - t0, 2),
        "by_era": by_era,
        "games": game_rows,
    }
    out_json = REPO / "engine" / "results" / "era-style-audit.json"
    out_md = REPO / "engine" / "results" / "era-style-audit.md"
    out_json.write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# Romantic vs. Positional Era Agreement Audit",
        "",
        f"Compares **Home (Gen 4, depth {KEPLER_DEPTH})**, **Material only (depth {KEPLER_DEPTH})**, "
        f"and **{sf.name} (depth {SF_DEPTH})** across {len(game_rows)} canonical human games "
        f"({payload['setup']['total_plies']} plies total).",
        "",
        "## Aggregated by era",
        "",
        "| Era | Plies | Home all (win) | Material all (win) | Stockfish all (win) | Home == SF | Mat == SF |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for era in ("romantic", "positional"):
        e = by_era[era]
        lines.append(
            f"| {era.title()} | {e['plies']} | {e['home_all_pct']}% ({e['home_win_pct']}%) | "
            f"{e['mat_all_pct']}% ({e['mat_win_pct']}%) | {e['sf_all_pct']}% ({e['sf_win_pct']}%) | "
            f"{e['home_eq_sf_pct']}% | {e['mat_eq_sf_pct']}% |"
        )
    lines += [
        "",
        "## Per game",
        "",
        "| Game | Era | Plies | Home all (win) | Material all (win) | SF all (win) | Home == SF |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in game_rows:
        lines.append(
            f"| {r['title']} | {r['era']} | {r['plies']} | {r['home_match_all_pct']}% ({r['home_match_win_pct']}%) | "
            f"{r['mat_match_all_pct']}% ({r['mat_match_win_pct']}%) | {r['sf_match_all_pct']}% ({r['sf_match_win_pct']}%) | "
            f"{r['home_eq_sf_pct']}% |"
        )
    lines += ["", f"Total elapsed: {payload['elapsed_s']:.1f}s (`scripts/audit/era_style_audit.py`)."]
    out_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_json} and {out_md} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
