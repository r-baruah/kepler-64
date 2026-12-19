// One line of commentary under the board. A pure function of two breakdowns and the move:
// it fills fixed templates with facts read from the engine's own report, and says nothing else.
//
// Template (one sentence):
//   "{Kepler's|Your} {piece} now pulls on {n} square(s)[ ({m} before)][, {clause}]."
// where the clause is at most one of
//   ", including {sq}, where it defends its {piece}"        (pieces that jump: knight, king, pawn)
//   ", blocked at {sq} by its own {piece}"                   (sliders: a ray whose last square holds its own piece)
//   ", including {sq}, where {your|Kepler's} {piece} stands" (hop-1 square holding an enemy piece)
// "n" is the number of squares at hop distance 1 of the moved piece after the move, "m" the same count
// for that piece before it moved.
import { FILES, sqIndex, sqName } from './chess';
import type { Breakdown, MoveInfo, PieceLetter, PieceReport } from './types';

const NAME: Record<PieceLetter, string> = { P: 'pawn', N: 'knight', B: 'bishop', R: 'rook', Q: 'queen', K: 'king' };

/** Ray directions as [file step, rank step] for each slider. */
const DIRS: Partial<Record<PieceLetter, [number, number][]>> = {
	R: [[1, 0], [-1, 0], [0, 1], [0, -1]],
	B: [[1, 1], [1, -1], [-1, 1], [-1, -1]],
	Q: [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]]
};

const bySquare = (b: Breakdown) => new Map(b.pieces.map((p) => [p.square, p]));

/** Higher rest mass first (the king has none, so it sorts last), then lower square index. */
function heaviest(ps: PieceReport[]): PieceReport | undefined {
	return [...ps].sort((a, b) => b.rest_mass - a.rest_mass || sqIndex(a.square) - sqIndex(b.square))[0];
}

function blockedRay(piece: PieceReport, occ: Map<string, PieceReport>): PieceReport | undefined {
	const dirs = DIRS[piece.piece];
	if (!dirs) return undefined;
	const reach = new Set(piece.hops[0]);
	const f0 = FILES.indexOf(piece.square[0]);
	const r0 = Number(piece.square[1]) - 1;
	const blockers: PieceReport[] = [];
	for (const [df, dr] of dirs) {
		let f = f0 + df;
		let r = r0 + dr;
		let last: string | null = null;
		while (f >= 0 && f < 8 && r >= 0 && r < 8 && reach.has(sqName(r * 8 + f))) {
			last = sqName(r * 8 + f);
			f += df;
			r += dr;
		}
		// Only claim a block when the ray could have gone on: there is a square beyond it on the board.
		const beyondOnBoard = f >= 0 && f < 8 && r >= 0 && r < 8;
		const hit = last ? occ.get(last) : undefined;
		if (hit && hit.color === piece.color && beyondOnBoard) blockers.push(hit);
	}
	return heaviest(blockers);
}

export function commentary(before: Breakdown, after: Breakdown, move: MoveInfo): string {
	const from = move.uci.slice(0, 2);
	const to = move.uci.slice(2, 4);
	const promo = move.uci[4]?.toUpperCase() as PieceLetter | undefined;
	const was = before.pieces.find((p) => p.square === from);
	if (!was) return '';
	const now = after.pieces.find((p) => p.square === to && p.color === was.color);
	if (!now) return '';

	const owner = move.mover === 'kepler' ? "Kepler's" : 'Your';
	const enemyOwner = move.mover === 'kepler' ? 'your' : "Kepler's";
	const kind = promo ? `new ${NAME[promo]}` : NAME[now.piece];
	const n = now.hops[0].length;
	const squares = n === 0 ? 'no squares' : `${n} square${n === 1 ? '' : 's'}`;
	const prior = promo || was.piece === 'K' ? '' : was.hops[0].length !== n ? ` (${was.hops[0].length} before)` : '';

	const occ = bySquare(after);
	const inReach = now.hops[0].map((s) => occ.get(s)).filter((p): p is PieceReport => !!p);
	const own = inReach.filter((p) => p.color === now.color);
	const enemy = inReach.filter((p) => p.color !== now.color);

	let clause = '';
	const slider = !!DIRS[now.piece];
	if (slider) {
		const b = blockedRay(now, occ);
		if (b) clause = `, blocked at ${b.square} by its own ${NAME[b.piece]}`;
	} else {
		const d = heaviest(own);
		if (d) clause = `, including ${d.square}, where it defends its ${NAME[d.piece]}`;
	}
	if (!clause) {
		const king = enemy.find((p) => p.piece === 'K');
		const e = king ?? heaviest(enemy);
		if (e) clause = `, including ${e.square}, where ${enemyOwner} ${NAME[e.piece]} stands`;
	}
	return `${owner} ${kind} now pulls on ${squares}${prior}${clause}.`;
}

export interface PhysicsReaction {
	tag: string;
	text: string;
	/** Optional move stamp (e.g. "2. Qf3") attached by GameStore so a reaction stays clear across a quiet reply. */
	move?: string;
}

export interface ReactionOpts {
	/** 1-based ply count after the move (1 = White's first move). */
	ply?: number;
}

/**
 * Deadpan one-line physics reaction driven purely by numeric thresholds on `before` and `after`
 * breakdowns. Returns `null` on routine moves so the panel only speaks up when something notable
 * happens in the field.
 */
export function physicsReaction(
	before: Breakdown,
	after: Breakdown,
	move: { uci: string },
	opts: ReactionOpts = {}
): PhysicsReaction | null {
	if (!before?.terms || !after?.terms || !before.pieces || !after.pieces) return null;
	const from = move.uci.slice(0, 2);
	const to = move.uci.slice(2, 4);
	const promo = move.uci[4]?.toUpperCase() as PieceLetter | undefined;
	const was = before.pieces.find((p) => p.square === from);
	if (!was) return null;
	const now = after.pieces.find((p) => p.square === to && p.color === was.color);
	if (!now) return null;

	const sign = was.color === 'white' ? 1 : -1;
	const dMat = sign * (after.terms.material - before.terms.material);
	const dSpace = sign * (after.terms.space - before.terms.space);
	const reachBefore = was.hops[0].length;
	const reachAfter = now.hops[0].length;
	const pieceName = NAME[now.piece];

	// 1. Accretion mass gain (Hunger / Genesis)
	const gained = now.accreted - was.accreted;
	if (gained >= 0.05) {
		return {
			tag: 'Mass absorbed',
			text: `Absorbed +${gained.toFixed(1)} ku on capture. That ${pieceName} now weighs ${now.carried_mass.toFixed(1)}.`
		};
	}

	// 2. Promotion
	if (promo) {
		const delta = Math.max(0, now.rest_mass - 1);
		return {
			tag: 'New mass',
			text: `Promoted to ${NAME[promo]}: +${delta.toFixed(1)} ku of fresh mass on the board.`
		};
	}

	// 3. Castling (king jumps two files)
	if (was.piece === 'K' && Math.abs(FILES.indexOf(from[0]) - FILES.indexOf(to[0])) === 2) {
		const queenside = to[0] === 'c';
		return {
			tag: 'Emergent',
			text: queenside
				? 'Castled queenside — no king-safety rule here, just a rook swung onto the central d-file.'
				: 'Castled with no king-safety rule — the rook just swung toward the center.'
		};
	}

	// 4. Anti-Gravity shrinking its own light cone or surrendering board control
	const antiGravity = (after.constants?.lambda_space ?? 1) < 0;
	if (antiGravity && reachBefore - reachAfter >= 2) {
		return {
			tag: 'Anti-gravity',
			text: `Shrank reach from ${reachBefore} to ${reachAfter} squares. Inverted space rewards holding less board.`
		};
	}
	if (antiGravity && dSpace >= 0.35) {
		return {
			tag: 'Anti-gravity',
			text: `Yielded board control for +${dSpace.toFixed(2)} ku — inverted space rewards holding less.`
		};
	}

	// 5. Material traded for held space
	if (!antiGravity && dMat <= -1.5 && dSpace >= 0.25) {
		return {
			tag: 'Mass → space',
			text: `Gave up ${Math.abs(dMat).toFixed(1)} ku of mass to claim +${dSpace.toFixed(2)} ku of held space.`
		};
	}

	// 6. Sharp spike in enemy pull on the opponent's king
	if (before.kings && after.kings) {
		const oppIdx = was.color === 'white' ? 1 : 0;
		const kBefore = before.kings[oppIdx];
		const kAfter = after.kings[oppIdx];
		const oppLabel = was.color === 'white' ? "Black's" : "White's";
		if (kBefore && kAfter) {
			const dStress = kAfter.stress - kBefore.stress;
			if (dStress >= 4.0 && kAfter.stress > kAfter.binding) {
				return {
					tag: 'King pull',
					text: `Enemy pull on ${oppLabel} king jumped to ${kAfter.stress.toFixed(1)} (support ${kAfter.binding.toFixed(1)}).`
				};
			}
		}
	}

	// 7. Early queen sortie (alien habit from F39)
	const ply = opts.ply ?? 0;
	if (ply > 0 && ply <= 10 && now.piece === 'Q') {
		const moveNum = Math.ceil(ply / 2);
		return {
			tag: 'Early queen',
			text: `Queen out on move ${moveNum}. At ${now.carried_mass.toFixed(1)} ku, it floods ${reachAfter} squares with pull.`
		};
	}

	// 8. Big surge in held space
	if (!antiGravity && dSpace >= 0.4) {
		return {
			tag: 'Space surge',
			text: `Held space jumped +${dSpace.toFixed(2)} ku — the ${pieceName} now pulls on ${reachAfter} squares.`
		};
	}

	// 9. Heavy piece stepped into heavy exposure (enemy pull >> friendly support)
	if (now.rest_mass >= 2.5 && now.energy >= 12) {
		return {
			tag: 'Exposed',
			text: `Unbound on ${to}: enemy pull outweighs friendly support on that ${pieceName}.`
		};
	}

	// 10. Boxed-in slider
	if (DIRS[now.piece] && reachAfter <= 2 && reachBefore > reachAfter) {
		return {
			tag: 'Blocked',
			text: `Hemmed in — that ${pieceName} only reaches ${reachAfter} ${reachAfter === 1 ? 'square' : 'squares'} past its blockers.`
		};
	}

	return null;
}
