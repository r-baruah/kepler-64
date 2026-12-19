<script lang="ts">
	import type { HistoryItem } from '$lib/game.svelte';

	interface Props {
		history: HistoryItem[];
		strip?: boolean;
		startMoveNumber?: number;
		startBlack?: boolean;
	}
	let { history, strip = false, startMoveNumber = 1, startBlack = false }: Props = $props();

	function score(h: HistoryItem): string {
		if (h.mover !== 'kepler') return '';
		if (h.mateIn !== null) return `#${Math.abs(h.mateIn)}`;
		if (h.scoreKu === null) return '';
		const v = h.scoreKu;
		const s = Math.abs(v).toFixed(2);
		return s === '0.00' ? s : (v > 0 ? '+' : '−') + s;
	}

	const offset = $derived(startBlack ? 1 : 0);
	const moveNumFor = (i: number) => startMoveNumber + Math.floor((i + offset) / 2);
</script>

{#if strip}
	<ol class="strip mono" aria-label="Moves">
		{#each history as h, i (i)}
			<li class:k={h.mover === 'kepler'}>
				{#if (i + offset) % 2 === 0}<span class="n">{moveNumFor(i)}</span>{:else if i === 0}<span class="n">{moveNumFor(i)}…</span>{/if}{h.san}
			</li>
		{/each}
	</ol>
{:else}
	<ol class="list mono" aria-label="Moves">
		{#if startBlack && history.length}
			<li class="n">{startMoveNumber}</li>
			<li class="dots">…</li>
		{/if}
		{#each history as h, i (i)}
			{#if (i + offset) % 2 === 0}<li class="n">{moveNumFor(i)}</li>{/if}
			<li class:k={h.mover === 'kepler'} title={h.mover === 'kepler' ? 'Kepler’s score, in ku (Kepler units)' : undefined}>
				{h.san}{#if score(h)}<span class="sc">{score(h)}</span>{/if}
			</li>
		{/each}
	</ol>
{/if}

<style>
	ol {
		margin: 0;
		padding: 0;
		list-style: none;
		font-size: 13px;
	}
	.list {
		display: grid;
		grid-template-columns: 24px 1fr 1fr;
		row-gap: 6px;
		max-height: 300px;
		overflow: auto;
		align-content: start;
	}
	.list .n,
	.list .dots {
		color: var(--faint);
	}
	.k {
		color: var(--accent);
	}
	.sc {
		margin-left: 6px;
		font-size: 12px;
		color: var(--muted);
	}
	.strip {
		display: flex;
		gap: 12px;
		overflow-x: auto;
		white-space: nowrap;
		padding: 4px 0;
		font-size: 13px;
		scrollbar-width: none;
	}
	.strip .n {
		color: var(--faint);
		margin-right: 4px;
	}
</style>
