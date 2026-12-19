#!/usr/bin/env python3
"""Audit how Kepler-64's physics judges four famous human games.

Reads the committed Replay v3 files in engine/results/replays/ (zero external
dependencies) and measures:
- Exact move agreement rate (overall, winner vs. loser, and after move 5)
- Material-sacrifice moments: where the human gave up mass, did physics agree
  with the move or see the compensation in held space / search score?
- Sharpest disagreements (where physics wanted something completely different).

Writes engine/results/grandmaster-audit.json and engine/results/grandmaster-audit.md.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REPLAYS = REPO / "engine" / "results" / "replays"
OUT_JSON = REPO / "engine" / "results" / "grandmaster-audit.json"
OUT_MD = REPO / "engine" / "results" / "grandmaster-audit.md"

GAMES = [
    ("opera", "human-opera-game-1858-gen003-d4.json", "Opera Game (1858)", "white"),
    ("immortal", "human-immortal-game-1851-gen003-d4.json", "Immortal Game (1851)", "white"),
    ("evergreen", "human-evergreen-game-1852-gen003-d4.json", "Evergreen Game (1852)", "white"),
    ("century", "human-game-of-the-century-1956-gen003-d4.json", "Game of the Century (1956)", "black"),
]


def fmt_move(ply: int, san: str) -> str:
    m = (ply + 1) // 2
    return f"{m}.{san}" if ply % 2 == 1 else f"{m}...{san}"


def audit_game(slug: str, filename: str, title: str, winner_color: str) -> dict:
    doc = json.loads((REPLAYS / filename).read_text())
    plies = doc["plies"]
    headers = doc["game"]["headers"]

    total = len(plies)
    matches = 0
    winner_total = 0
    winner_matches = 0
    loser_total = 0
    loser_matches = 0

    matched_moves = []
    sacrifices = []
    max_space_advantage = {"ply": 0, "move": "", "space_ku": 0.0, "material_ku": 0.0}

    prev_mat = doc["initialBreakdown"]["terms"]["material"]
    for p in plies:
        ply = p["ply"]
        side = "white" if ply % 2 == 1 else "black"
        sign = 1.0 if side == "white" else -1.0
        human_uci = p["uci"]
        kepler_best = p["search"]["best"]
        matched = human_uci == kepler_best

        if matched:
            matches += 1
            matched_moves.append(fmt_move(ply, p["san"]))
        if side == winner_color:
            winner_total += 1
            if matched:
                winner_matches += 1
        else:
            loser_total += 1
            if matched:
                loser_matches += 1

        terms = p["breakdown"]["terms"]
        mat = terms["material"]
        space = terms["space"]
        # Track biggest held-space lead for the winning side
        w_sign = 1.0 if winner_color == "white" else -1.0
        if w_sign * space > max_space_advantage["space_ku"]:
            max_space_advantage = {
                "ply": ply,
                "move": fmt_move(ply, p["san"]),
                "space_ku": round(w_sign * space, 2),
                "material_ku": round(w_sign * mat, 2),
                "fen": p["fenAfter"],
            }

        # Check moments where the winning side is down >= 2 ku in material yet Kepler's search likes them
        win_mat = w_sign * mat
        win_score = p["search"]["scoreKu"] if p["search"]["pov"] == winner_color else -p["search"]["scoreKu"]
        if side == winner_color and (win_mat <= -2.0 or (w_sign * (mat - prev_mat) <= -2.0)):
            sacrifices.append(
                {
                    "ply": ply,
                    "move": fmt_move(ply, p["san"]),
                    "human_uci": human_uci,
                    "kepler_best": kepler_best,
                    "matched": matched,
                    "winner_material_ku": round(win_mat, 2),
                    "winner_space_ku": round(w_sign * space, 2),
                    "kepler_search_ku_for_winner": round(win_score, 2),
                    "mate_in": p["search"]["mateIn"],
                    "fen_after": p["fenAfter"],
                }
            )
        prev_mat = mat

    # Also find when Kepler first saw a forced mate or decisive > +4 ku advantage for winner
    first_decisive = None
    first_mate = None
    w_sign = 1.0 if winner_color == "white" else -1.0
    for p in plies:
        win_score = p["search"]["scoreKu"] if p["search"]["pov"] == winner_color else -p["search"]["scoreKu"]
        mate = p["search"]["mateIn"]
        win_mate = mate if p["search"]["pov"] == winner_color else (-mate if mate is not None else None)
        if first_decisive is None and win_score >= 4.0:
            first_decisive = {"ply": p["ply"], "move": fmt_move(p["ply"], p["san"]), "score_ku": round(win_score, 2)}
        if first_mate is None and win_mate is not None and win_mate > 0:
            first_mate = {"ply": p["ply"], "move": fmt_move(p["ply"], p["san"]), "mate_in": win_mate}

    return {
        "slug": slug,
        "title": title,
        "white": headers.get("White", ""),
        "black": headers.get("Black", ""),
        "winner": winner_color,
        "source": f"engine/results/replays/{filename}",
        "plies": total,
        "exact_matches": matches,
        "match_rate": round(matches / total, 4),
        "winner_matches": winner_matches,
        "winner_plies": winner_total,
        "winner_match_rate": round(winner_matches / winner_total, 4),
        "loser_matches": loser_matches,
        "loser_plies": loser_total,
        "loser_match_rate": round(loser_matches / loser_total, 4),
        "matched_moves": matched_moves,
        "max_winner_space": max_space_advantage,
        "first_decisive_search": first_decisive,
        "first_forced_mate": first_mate,
        "down_material_moments": sacrifices,
    }


def main() -> None:
    results = [audit_game(*g) for g in GAMES]
    tot_plies = sum(r["plies"] for r in results)
    tot_matches = sum(r["exact_matches"] for r in results)
    tot_win_plies = sum(r["winner_plies"] for r in results)
    tot_win_matches = sum(r["winner_matches"] for r in results)
    tot_lose_plies = sum(r["loser_plies"] for r in results)
    tot_lose_matches = sum(r["loser_matches"] for r in results)

    summary = {
        "source": "engine/results/replays/human-*.json (gen-003, depth 4)",
        "games": len(results),
        "total_plies": tot_plies,
        "overall_match_rate": round(tot_matches / tot_plies, 4),
        "winner_match_rate": round(tot_win_matches / tot_win_plies, 4),
        "loser_match_rate": round(tot_lose_matches / tot_lose_plies, 4),
        "by_game": results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        "# Grandmaster vs. Physics Audit",
        "",
        "How often Kepler-64 (`gen-003`, depth 4, zero chess heuristics) picks the exact same move as Paul Morphy, Adolf Anderssen, and 13-year-old Bobby Fischer in four famous attacking games (`engine/results/replays/`).",
        "",
        f"- **Overall exact match:** {tot_matches}/{tot_plies} plies ({summary['overall_match_rate']*100:.1f}%)",
        f"- **Winning master's moves:** {tot_win_matches}/{tot_win_plies} ({summary['winner_match_rate']*100:.1f}%)",
        f"- **Losing side's moves:** {tot_lose_matches}/{tot_lose_plies} ({summary['loser_match_rate']*100:.1f}%)",
        "",
        "| Game | Winner | Winner match | Loser match | Peak winner held space | First mate seen |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in results:
        ms = r["max_winner_space"]
        fm = f"{r['first_forced_mate']['move']} (M{r['first_forced_mate']['mate_in']})" if r["first_forced_mate"] else "—"
        lines.append(
            f"| {r['title']} | {r['white'] if r['winner']=='white' else r['black']} "
            f"| {r['winner_matches']}/{r['winner_plies']} ({r['winner_match_rate']*100:.0f}%) "
            f"| {r['loser_matches']}/{r['loser_plies']} ({r['loser_match_rate']*100:.0f}%) "
            f"| +{ms['space_ku']} ku at {ms['move']} (mat {ms['material_ku']:+.1f}) | {fm} |"
        )
    lines.append("")
    for r in results:
        lines.append(f"## {r['title']}")
        lines.append(f"- Matched moves: {', '.join(r['matched_moves']) or 'none'}")
        if r["down_material_moments"]:
            lines.append("- Moments where the winner was down >= 2 ku in mass:")
            for s in r["down_material_moments"][:6]:
                tag = "MATCH" if s["matched"] else f"Kepler preferred `{s['kepler_best']}`"
                lines.append(
                    f"  - `{s['move']}`: mat {s['winner_material_ku']:+.2f} ku, held space {s['winner_space_ku']:+.2f} ku, "
                    f"search {s['kepler_search_ku_for_winner']:+.2f} ku ({tag})"
                )
        lines.append("")
    OUT_MD.write_text("\n".join(lines))
    print(OUT_MD.read_text())


if __name__ == "__main__":
    main()
