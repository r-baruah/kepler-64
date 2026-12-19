<script lang="ts">
	// Live per-law balance for the current board position, from Kepler's side (or White in Watch mode).
	// Shows why the physics likes or dislikes the position (Mass, Held space, Exposure, plus
	// Roche / Tidal load in universes where those laws are active), plus a deadpan one-line reaction.
	import type { PhysicsReaction } from '$lib/commentary';
	import type { Breakdown, Constants, Side } from '$lib/types';

	interface Props {
		terms: Breakdown['terms'] | null;
		side: Side;
		constants: Constants;
		slug: string;
		reaction?: PhysicsReaction | null;
		caption?: string;
	}
	let { terms, side, constants, slug, reaction = null, caption = 'Board physics' }: Props = $props();

	const sign = $derived(side === 'white' ? 1 : -1);

	interface Row {
		id: string;
		label: string;
		val: number;
		title: string;
	}

	const rows = $derived.by((): Row[] => {
		if (!terms) return [];
		const out: Row[] = [
			{ id: 'mat', label: 'Mass', val: sign * terms.material, title: 'Rest mass on the board (pawn = 1 ku)' },
			{ id: 'space', label: 'Space', val: sign * terms.space, title: 'Squares held by stronger pull' },
			{ id: 'bind', label: 'Exposure', val: sign * terms.bind, title: 'Binding energy: defenders vs. enemy pull on pieces' }
		];
		if (slug === 'strong-roche') {
			out.push({ id: 'roche', label: 'Roche', val: sign * terms.roche, title: 'King breaking-point term' });
		}
		if (constants.lambda_tide > 0 || Math.abs(terms.tide) > 0.005) {
			out.push({ id: 'tide', label: 'Tide', val: sign * terms.tide, title: 'Enemy pull dragging on the king' });
		}
		return out;
	});

	const maxAbs = $derived(Math.max(1, ...rows.map((r) => Math.abs(r.val))));

	function fmt(v: number): string {
		const s = Math.abs(v).toFixed(2);
		return s === '0.00' ? '0.00' : (v > 0 ? '+' : '−') + s;
	}
</script>

{#if rows.length}
	<div class="fb" aria-label="Physics breakdown for current board">
		<div class="cap">{caption}</div>
		<ul class="rows">
			{#each rows as r (r.id)}
				{@const pct = Math.min(100, (Math.abs(r.val) / maxAbs) * 100)}
				<li title={r.title}>
					<span class="lbl">{r.label}</span>
					<span class="meter" aria-hidden="true">
						<span class="half neg">{#if r.val < -0.005}<span class="fill" style:width="{pct}%"></span>{/if}</span>
						<span class="mid"></span>
						<span class="half pos">{#if r.val > 0.005}<span class="fill" style:width="{pct}%"></span>{/if}</span>
					</span>
					<span class="val" class:pos={r.val > 0.005} class:neg={r.val < -0.005}>{fmt(r.val)}</span>
				</li>
			{/each}
		</ul>
		{#if reaction}
			<p class="react" aria-live="polite">
				<span class="rtag mono">{reaction.tag}</span>{#if reaction.move}<span class="rmove mono">{reaction.move}</span>{/if}
				{reaction.text}
			</p>
		{/if}
	</div>
{/if}

<style>
	.fb {
		display: flex;
		flex-direction: column;
		gap: 6px;
		width: 100%;
		padding-top: 10px;
		border-top: 1px solid var(--line);
	}
	.cap {
		font-size: var(--t-xs);
		color: var(--faint);
	}
	.rows {
		list-style: none;
		margin: 0;
		padding: 0;
		display: flex;
		flex-direction: column;
		gap: 5px;
	}
	li {
		display: grid;
		grid-template-columns: 54px minmax(36px, 1fr) 44px;
		align-items: center;
		gap: 6px;
		font-size: var(--t-xs);
	}
	.lbl {
		color: var(--muted);
		white-space: nowrap;
	}
	.meter {
		display: grid;
		grid-template-columns: 1fr 1px 1fr;
		align-items: center;
		height: 4px;
		background: var(--line);
		border-radius: 2px;
		overflow: hidden;
	}
	.mid {
		height: 6px;
		background: var(--line-strong);
	}
	.half {
		display: flex;
		height: 100%;
	}
	.half.neg {
		justify-content: flex-end;
	}
	.half.pos {
		justify-content: flex-start;
	}
	.fill {
		display: block;
		height: 100%;
		background: var(--ink-2);
		transition: width 0.25s var(--ease);
	}
	.half.pos .fill {
		background: var(--accent);
	}
	.val {
		text-align: right;
		font-family: var(--font-mono);
		font-variant-numeric: tabular-nums;
		color: var(--muted);
	}
	.val.pos {
		color: var(--accent);
	}
	.val.neg {
		color: var(--ink);
	}
	.react {
		margin: 6px 0 0;
		padding: 8px 10px;
		border-radius: 8px;
		background: var(--soft);
		font-size: 12.5px;
		line-height: 1.45;
		color: var(--ink-2);
	}
	.rtag {
		display: inline-block;
		margin-right: 5px;
		font-size: 10.5px;
		font-weight: 500;
		text-transform: uppercase;
		letter-spacing: 0.04em;
		color: var(--accent);
	}
	.rmove {
		display: inline-block;
		margin-right: 5px;
		font-size: 11px;
		color: var(--muted);
	}
	@media (max-width: 899px) {
		.fb {
			padding-top: 8px;
			margin-top: 2px;
		}
		.rows {
			display: grid;
			grid-template-columns: repeat(auto-fit, minmax(84px, 1fr));
			gap: 8px;
		}
		li {
			grid-template-columns: auto 1fr;
			grid-template-rows: auto auto;
			gap: 3px 6px;
		}
		.meter {
			grid-column: 1 / -1;
			order: 3;
		}
		.val {
			font-size: 11.5px;
		}
		.react {
			margin-top: 4px;
			padding: 6px 8px;
			font-size: 12px;
			line-height: 1.4;
		}
	}
</style>
