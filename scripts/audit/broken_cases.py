#!/usr/bin/env python3
"""Where the Broken Laws Fail — automated position hunter.

Scans real positions from Kepler's balanced opening suite and self-play/ladder
replays, comparing Home (Gen 4) against:
  - Material-only (where physics finds space/exposure that material misses)
  - Hunger (accretion = 0.8: capture-greedy divergences)
  - Roche (beta = 10: king-panic divergences)
  - Undertow (lambda_tide = 0.1: king-drag divergences)
  - Anti-Gravity (lambda_space = -0.126: center-fleeing divergences)

Ranks the top concrete disagreements with exact FENs, moves, and term
breakdowns so the best 3-4 can be showcased in the README and website.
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
REPLAYS = REPO / "engine" / "results" / "replays"
OUT_JSON = REPO / "engine" / "results" / "broken-cases.json"
OUT_MD = REPO / "engine" / "results" / "broken-cases.md"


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

    def search_fen(self, fen: str, depth: int = 4) -> dict:
        self._send(f"position fen {fen}")
        self._send(f"go depth {depth}")
        lines = self._read_until("bestmove")
        best = lines[-1].split()[1]
        breakdown = {}
        score_ku = 0.0
        pv: list[str] = []
        for l in lines:
            if l.startswith("info string breakdown "):
                breakdown = json.loads(l[len("info string breakdown "):])
            if " score " in l and " pv " in l:
                score_ku = _parse_score_ku(l)
                pv = l.split(" pv ", 1)[1].split()[:6]
        return {"best": best, "score_ku": round(score_ku, 2), "pv": pv, "breakdown": breakdown}

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def _parse_score_ku(line: str, default: float = 0.0) -> float:
    m_cp = re.search(r"score cp ([+-]?\d+)", line)
    if m_cp:
        return int(m_cp.group(1)) / 100.0
    m_mate = re.search(r"score mate ([+-]?\d+)", line)
    if m_mate:
        m = int(m_mate.group(1))
        return (300.0 - 0.01 * abs(m)) if m >= 0 else -(300.0 - 0.01 * abs(m))
    return default


def sample_positions() -> list[dict]:
    """Pull middlegame positions from committed replays and closed-blunder suite."""
    positions: list[dict] = []
    seen: set[str] = set()

    # 1. v0 closed blunders suite (rich closed-position tests)
    closed_epd = REPO / "engine" / "data" / "suites" / "v0_closed_blunders.epd"
    if closed_epd.exists():
        for i, raw in enumerate(closed_epd.read_text().splitlines(), 1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            fen = " ".join(s.split()[:4]) + " 0 1"
            if fen not in seen:
                seen.add(fen)
                positions.append({"source": f"v0_closed_blunders#{i}", "fen": fen})

    # 2. Sample middlegame positions from committed replays (plies 12..50 every 4 plies)
    for fname in [
        "human-opera-game-1858-gen003-d4.json",
        "human-game-of-the-century-1956-gen003-d4.json",
        "ladder-win-sf2300-gen003-d4.json",
        "ladder-loss-sf2300-gen003-d4.json",
        "selfplay-gen003-d4-s9.json",
        "selfplay-gen003-d4-s6.json",
    ]:
        p = REPLAYS / fname
        if not p.exists():
            continue
        doc = json.loads(p.read_text())
        for ply_obj in doc["plies"]:
            ply = ply_obj["ply"]
            if 10 <= ply <= 56 and ply % 4 == 0:
                fen = ply_obj["fenAfter"]
                if fen not in seen:
                    seen.add(fen)
                    positions.append({"source": f"{fname}:ply{ply}", "fen": fen})
    return positions


def main() -> None:
    positions = sample_positions()
    print(f"[cases] scanning {len(positions)} positions across 5 universes...", flush=True)

    clients = {
        "home": UciClient(REPO / "engine/data/generations/gen-004.json"),
        "material": UciClient(REPO / "engine/data/ablations/gen001-material-only.json"),
        "hunger": UciClient(REPO / "engine/data/ablations/gen004-accretion.json"),
        "roche": UciClient(REPO / "engine/data/ablations/gen004-strong-roche.json"),
        "antigravity": UciClient(REPO / "engine/data/ablations/gen004-antigravity.json"),
    }

    buckets: dict[str, list[dict]] = {
        "material_vs_home": [],
        "hunger_vs_home": [],
        "roche_vs_home": [],
        "antigravity_vs_home": [],
    }

    try:
        for item in positions:
            fen = item["fen"]
            h = clients["home"].search_fen(fen, depth=4)
            # Only inspect non-trivial positions (not already mate)
            if abs(h["score_ku"]) > 20.0:
                continue

            for key, bucket in [
                ("material", "material_vs_home"),
                ("hunger", "hunger_vs_home"),
                ("roche", "roche_vs_home"),
                ("antigravity", "antigravity_vs_home"),
            ]:
                other = clients[key].search_fen(fen, depth=4)
                if other["best"] == h["best"]:
                    continue
                side_to_move = fen.split()[1]
                clients["home"]._send(f"position fen {fen} moves {other['best']}")
                clients["home"]._send("go depth 3")
                ol = clients["home"]._read_until("bestmove")
                other_eval_by_home = 0.0
                for l in ol:
                    if " score " in l:
                        # Opponent POV after move -> negate for mover POV.
                        other_eval_by_home = -_parse_score_ku(l)

                delta_ku = round(h["score_ku"] - other_eval_by_home, 2)
                if delta_ku >= 0.4:
                    buckets[bucket].append({
                        "source": item["source"],
                        "fen": fen,
                        "turn": side_to_move,
                        "home_move": h["best"],
                        "home_score_ku": h["score_ku"],
                        "other_move": other["best"],
                        "other_score_ku": other["score_ku"],
                        "home_eval_of_other_move_ku": round(other_eval_by_home, 2),
                        "home_loss_ku": delta_ku,
                        "other_breakdown": other["breakdown"],
                        "home_breakdown": h["breakdown"],
                    })
    finally:
        for c in clients.values():
            c.close()

    for b in buckets.values():
        b.sort(key=lambda x: x["home_loss_ku"], reverse=True)

    summary = {k: v[:10] for k, v in buckets.items()}
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        "# Where the Broken Laws Fail — Top Candidate Positions",
        "",
        f"Scanned {len(positions)} real positions at depth 4, ranked by how much Home (Gen 4) thinks the alternate universe blundered (`home_loss_ku`).",
        "",
    ]
    for title, key in [
        ("Hunger (accretion) vs. Home", "hunger_vs_home"),
        ("Roche (strong king limit) vs. Home", "roche_vs_home"),
        ("Anti-Gravity (inverted space) vs. Home", "antigravity_vs_home"),
        ("Material-only vs. Home (Disagreement Spotlight)", "material_vs_home"),
    ]:
        lines.append(f"## {title}")
        top = summary[key][:5]
        if not top:
            lines.append("_No divergences >= 0.4 ku found._")
        for i, row in enumerate(top, 1):
            lines.append(
                f"{i}. **{row['source']}** (`{row['turn']}` to move) — "
                f"Home plays `{row['home_move']}` ({row['home_score_ku']:+.2f} ku), "
                f"variant plays `{row['other_move']}` (Home rates it {row['home_eval_of_other_move_ku']:+.2f} ku → **−{row['home_loss_ku']:.2f} ku**)"
            )
            lines.append(f"   - FEN: `{row['fen']}`")
        lines.append("")

    OUT_MD.write_text("\n".join(lines))
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
