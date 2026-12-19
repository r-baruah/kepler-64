<script lang="ts">
	import { onMount, tick } from 'svelte';
	import Board from '$lib/components/Board.svelte';
	import ConstantsPlate from '$lib/components/ConstantsPlate.svelte';
	import Dock from '$lib/components/Dock.svelte';
	import FieldLegend from '$lib/components/FieldLegend.svelte';
	import ForceBreakdown from '$lib/components/ForceBreakdown.svelte';
	import Header from '$lib/components/Header.svelte';
	import Landing from '$lib/components/Landing.svelte';
	import KingReadout from '$lib/components/KingReadout.svelte';
	import PgnActions from '$lib/components/PgnActions.svelte';
	import MoveList from '$lib/components/MoveList.svelte';
	import Sheet from '$lib/components/Sheet.svelte';
	import UniverseSystem from '$lib/components/UniverseSystem.svelte';
	import WeightsFigure from '$lib/components/WeightsFigure.svelte';
	import { diffLines } from '$lib/constants';
	import { GameStore, resultText, type FieldMode } from '$lib/game.svelte';
	import { motionOK } from '$lib/theme';
	import type { Side } from '$lib/types';

	let { data } = $props();
	// svelte-ignore state_referenced_locally
	const game = new GameStore(data.facts);

	onMount(() => {
		// `?fen=` starts from a given position (used for testing, e.g. a mate in one).
		const fen = new URLSearchParams(location.search).get('fen');
		void game.boot(fen);
		return () => game.dispose();
	});

	const active = $derived(game.active);
	const watching = $derived(game.mode === 'watch');
	const field = $derived((game.fieldMode === 'pull' || game.vision) && game.snap ? game.snap.breakdown.field : null);
	const top = $derived<Side>(game.bottom === 'white' ? 'black' : 'white');
	const whoIs = (s: Side) => {
		if (watching) return s === 'white' ? game.watchWhite.name : game.watchBlack.name;
		return s === game.human ? 'You' : 'Kepler';
	};
	const fmt = (n: number) => n.toLocaleString('en-US');
	/** Variants are Home's constants with one law changed: never trained, so no game count. */
	const gamesOf = (p: { variant: boolean; selfPlayGames: number }) =>
		p.variant ? 'Variant of Home, not trained' : p.selfPlayGames > 0 ? `${fmt(p.selfPlayGames)} games of self-play` : 'No self-play yet';
	const gamesText = $derived(gamesOf(game.preset));
	let showConstants = $state(false);
	const view = $derived(game.keplerView);
	// Rounded first, so a tiny negative score never shows as "−0.00".
	const viewText = $derived.by(() => {
		if (view === null) return '—';
		const s = Math.abs(view).toFixed(2);
		return s === '0.00' ? s : (view > 0 ? '+' : '−') + s;
	});
	const over = $derived(game.over);
	const boardLabel = $derived(`Chess board. ${game.snap ? game.snap.state.fen : ''}`);
	const moves = $derived(Math.ceil(game.history.length / 2));
	const maxNodes = $derived(Math.max(...data.facts.levels.map((l) => l.nodes)));
	const FIELD_MODES: [FieldMode, string][] = [
		['pull', 'Pull'],
		['cones', 'Light cones'],
		['off', 'Off']
	];
	const WATCH_SPEEDS: [number, string][] = [
		[1500, '0.6×'],
		[900, '1×'],
		[350, '2.5×']
	];
	const FEATURED_FIGHTS: { w: string; b: string; note: string }[] = [
		{ w: 'champion', b: 'antigravity', note: 'Space-hungry vs. pacifist' },
		{ w: 'accretion', b: 'vacuum', note: 'Weight-eating vs. unspread pull' },
		{ w: 'champion', b: 'gen-0', note: 'Learned Gen 4 vs. hand-set Gen 0' },
		{ w: 'strong-roche', b: 'tidal-load', note: 'Two rejected king laws head-to-head' }
	];

	let pickWhite = $state('champion');
	let pickBlack = $state('antigravity');
	$effect(() => {
		if (game.sheet === 'matchup') {
			pickWhite = game.watchWhiteSlug;
			pickBlack = game.watchBlackSlug;
		}
	});

	let now = $state(0);
	$effect(() => {
		if (!game.thinking) return;
		now = performance.now();
		const t = setInterval(() => (now = performance.now()), 100);
		return () => clearInterval(t);
	});

	/** Header nav: landing sections live below the hero, so go back to it first if a game is open. */
	async function nav(id: string) {
		if (game.active) {
			await game.goHome();
			if (game.active) return;
			await tick();
		}
		document.getElementById(id)?.scrollIntoView({ behavior: motionOK() ? 'smooth' : 'auto', block: 'start' });
	}
	async function home() {
		if (game.active) await game.goHome();
		else window.scrollTo({ top: 0, behavior: motionOK() ? 'smooth' : 'auto' });
	}

	/** From the landing: start a game in that universe, back at the top of the page. */
	async function playUniverse(slug: string) {
		await game.setPreset(slug);
		window.scrollTo({ top: 0, behavior: 'auto' });
		await game.start('white');
	}

	/** From the landing: jump straight into watching two universes fight. */
	async function watchUniverses(whiteSlug: string, blackSlug: string) {
		window.scrollTo({ top: 0, behavior: 'auto' });
		await game.startWatch(whiteSlug, blackSlug);
	}

	/** From the landing: load a specific endgame or broken-law position and play it. */
	async function playPosition(fen: string, slug?: string) {
		window.scrollTo({ top: 0, behavior: 'auto' });
		await game.startPosition(fen, slug);
	}

	const elapsed = $derived(game.thinking ? Math.max(0, now - game.thinkStart) / 1000 : 0);

	// Phone: the PGN export menu at the right end of the move strip (shown once a move has been played).
	let pgnOpen = $state(false);
	let pgnMenu = $state<HTMLElement | null>(null);
	let pgnButton = $state<HTMLButtonElement | null>(null);
	$effect(() => {
		if (!game.history.length || game.sheet || !active) pgnOpen = false;
	});
	function pgnOutside(e: PointerEvent) {
		if (pgnOpen && pgnMenu && !pgnMenu.contains(e.target as Node)) pgnOpen = false;
	}
	function pgnKey(e: KeyboardEvent) {
		if (pgnOpen && e.key === 'Escape') {
			pgnOpen = false;
			pgnButton?.focus();
		}
	}

	const activePreset = $derived(watching ? game.watchWhite : game.preset);
	const fbSide = $derived<Side>(watching ? 'white' : game.keplerSide);
	const fbCaption = $derived(watching ? `${game.watchWhite.name} vs ${game.watchBlack.name}` : 'Board physics');
	const activeMoverSide = $derived<Side | null>(game.thinking ? (watching ? game.turnSide : game.keplerSide) : null);
</script>

<svelte:window onpointerdown={pgnOutside} onkeydown={pgnKey} />

<svelte:head>
	<title>Kepler-64</title>
	<meta name="description" content="A chess engine whose evaluation is four physics equations on a 2D board and ten learned constants. Play against it or watch two universes fight in your browser." />
</svelte:head>

<Header onhome={home} onnav={nav} playing={active} />

<main class="stage" data-mode={active ? 'play' : 'rest'} data-watch={watching ? 'true' : undefined}>
	<!-- Hero text: the landing's first screen. Hidden once a game or fight starts. -->
	<div class="hero-col">
		<h1 class="h1">What happens when physics plays chess?</h1>
		<p class="sub">
			Pieces carry weight. Their pull travels along legal moves and stops at the first piece in the way. Four equations and ten learned constants — play it here or pit two universes against each other.
		</p>
		<div class="cta">
			<button class="primary" onclick={() => game.start('white')} disabled={game.status === 'nowasm'}>Play White</button>
			<button class="secondary" onclick={() => game.start('black')} disabled={game.status === 'nowasm'}>Play Black</button>
		</div>
		<button class="watch-cta" onclick={() => game.startWatch('champion', 'antigravity')} disabled={game.status === 'nowasm'}>
			<span class="wdot" aria-hidden="true"></span>
			Watch two universes fight <span aria-hidden="true">&rarr;</span>
		</button>
		<div class="hero-proof mono">
			<span>+{data.facts.landing.ablation.elo} Elo over material</span>
			<span aria-hidden="true">&middot;</span>
			<span>{data.facts.landing.externalMatch.scorePercent}% vs Rustic 3.0</span>
			<span aria-hidden="true">&middot;</span>
			<span>{data.facts.presets.length} universes</span>
		</div>
	</div>

	<!-- Left (desktop) / top (phone) while playing or watching -->
	<section class="view" aria-label="Physics evaluation">
		<div class="viewhead">
			<div class="viewnum">
				<div class="cap">{watching ? `${game.watchWhite.name}'s view` : "Kepler's view"}</div>
				<div class="num" class:pos={view !== null && view > 0}>{viewText}</div>
				<div class="cap" title="Kepler units: one pawn's weight is 1">ku, pawn = 1</div>
			</div>
			{#if watching}
				<button class="meta" onclick={() => (game.sheet = 'matchup')}>{game.watchWhite.name} vs<br />{game.watchBlack.name}</button>
			{:else}
				<button class="meta" onclick={() => (game.sheet = 'universe')}>{game.preset.name}<br />{game.level.name} level</button>
			{/if}
		</div>
		<ForceBreakdown
			terms={game.snap?.breakdown.terms ?? null}
			side={fbSide}
			constants={activePreset.constants}
			slug={activePreset.slug}
			reaction={game.reaction}
			caption={fbCaption}
		/>
		<div class="legendcol">
			<div class="cap">{game.vision ? 'Kepler Vision' : 'Field'}</div>
			{#if game.vision}
				<p class="vlegend">Circle area = piece weight. Dashed red ring = exposed. Lines = direct pull.</p>
			{:else}
				<FieldLegend mode={game.fieldMode} c={activePreset.constants.c} />
			{/if}
		</div>
	</section>

	<section class="center">
		{#if game.status === 'nowasm'}
			<div class="note card" role="alert">
				<h2>Kepler needs WebAssembly</h2>
				<p>This browser can't run it, so the engine can't start here. Kepler-64 is open source: you can run the same engine from the command line.</p>
				<a href="https://github.com/r-baruah/kepler-64">Kepler-64 on GitHub</a>
			</div>
		{:else}
			<div class="row top" class:hide={!active}>
				<span class="who">
					<span class="swatch {top}" aria-hidden="true"></span>
					{whoIs(top)}
					{#if activeMoverSide === top}<span class="status" role="status"><span class="pip"></span>Thinking {elapsed.toFixed(1)} s</span>{/if}
				</span>
				<KingReadout king={game.king(top)} who={whoIs(top)} />
			</div>

			<div class="boardwrap">
				<Board
					placement={game.placement}
					bottom={game.bottom}
					{field}
					piecesReport={game.snap?.breakdown.pieces ?? null}
					vision={game.vision}
					cones={game.cones}
					pulse={game.pulse}
					lastMove={game.lastMove}
					moveId={game.history.length}
					selected={game.selected}
					targets={game.targets}
					check={game.checkSquare}
					label={boardLabel}
					onselectown={(sq) => game.selectOwn(sq)}
					ontap={(sq) => game.tap(sq)}
					onmove={(f, t) => game.tryMove(f, t)}
				/>
				{#if game.promotion}
					<div class="promo" role="dialog" aria-label="Choose a piece">
						{#each [['q', 'Queen'], ['r', 'Rook'], ['b', 'Bishop'], ['n', 'Knight']] as [l, name] (l)}
							<button onclick={() => game.choosePromotion(l as 'q' | 'r' | 'b' | 'n')}>
								<img src="/pieces/{game.human === 'white' ? 'w' : 'b'}{l.toUpperCase()}.svg" alt={name} width="44" height="44" />
							</button>
						{/each}
					</div>
				{/if}
			</div>

			<div class="row bottom" class:hide={!active}>
				<span class="who">
					<span class="swatch {game.bottom}" aria-hidden="true"></span>
					{whoIs(game.bottom)}
					{#if !watching && game.myTurn && game.bottom === game.human}
						<span class="status accent">Your move</span>
					{:else if activeMoverSide === game.bottom}
						<span class="status" role="status"><span class="pip"></span>Thinking {elapsed.toFixed(1)} s</span>
					{/if}
				</span>
				<KingReadout king={game.king(game.bottom)} who={whoIs(game.bottom)} />
			</div>

			{#if !active}
				<div class="restbar">
					{#if game.vision}
						<span class="vkey">Circle area = weight &middot; Dashed = king &middot; Lines = direct pull</span>
					{:else}
						<FieldLegend mode="pull" c={game.preset.constants.c} compact />
					{/if}
					<button class="vision-chip" class:on={game.vision} aria-pressed={game.vision} onclick={() => game.toggleVision()}>
						<svg width="14" height="14" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="6.5" fill="none" stroke="currentColor" stroke-width="1.6" /><circle cx="10" cy="10" r="2.5" fill="currentColor" /></svg>
						Kepler Vision
					</button>
				</div>
				<div class="figure">
					<WeightsFigure constants={game.preset.constants} universe={game.preset.name} onchange={() => (game.sheet = 'universe')} />
				</div>
			{:else}
				<div class="line" class:isover={over} aria-live="polite">
					{#if game.status === 'loading'}
						<span class="muted">{watching ? 'Loading both universes…' : 'Kepler is waking up.'}</span>
					{:else if game.status === 'error'}
						<span>The engine stopped. Reload the page to start again.</span>
					{:else if over && game.snap}
						<div class="over">
							<div class="res">
								<strong>{resultText(game.snap.state, game.human, watching ? { white: game.watchWhite.name, black: game.watchBlack.name } : undefined)}</strong>
								<span class="muted num">
									{moves} {moves === 1 ? 'move' : 'moves'} &middot; {watching ? `${game.watchWhite.name} vs ${game.watchBlack.name}` : game.preset.name}
								</span>
							</div>
							<div class="overpgn"><PgnActions {game} /></div>
							<div class="overbtns">
								{#if watching}
									<button class="secondary sm" onclick={() => (game.sheet = 'matchup')}>New matchup</button>
									<button class="primary sm" onclick={() => game.startWatch()}>Rematch</button>
								{:else}
									<button class="secondary sm" onclick={() => (game.sheet = 'universe')}>Universe</button>
									<button class="primary sm" onclick={() => game.start(game.human)}>Play again</button>
								{/if}
							</div>
						</div>
					{:else if watching}
						{#if game.line}
							<span><span class="meta2 num">{game.lineMeta}</span> {game.line}</span>
						{:else}
							<span class="muted">{game.watchWhite.name} (White) vs {game.watchBlack.name} (Black) — live at ~1 move/sec.</span>
						{/if}
					{:else if game.thinking}
						<span class="muted">Kepler is thinking.</span>
						<button class="secondary sm" onclick={() => game.moveNow()}>Move now</button>
					{:else if game.line}
						<span><span class="meta2 num">{game.lineMeta}</span> {game.line}</span>
					{:else if game.snap?.state.inCheck}
						<span class="muted">Check.</span>
					{:else}
						<span class="muted">{game.myTurn ? 'Your move. Tap a piece, then a square.' : ''}</span>
					{/if}
				</div>
				<div class="strip">
					<div class="stripmoves"><MoveList history={game.history} strip startMoveNumber={game.startMoveNumber} startBlack={game.startBlack} /></div>
					{#if game.history.length}
						<div class="pgnmenu" bind:this={pgnMenu}>
							<button bind:this={pgnButton} class="pgnbtn" aria-label="Export PGN" aria-expanded={pgnOpen} aria-controls="pgn-menu" onclick={() => (pgnOpen = !pgnOpen)}>
								<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 3.5v9M6.5 9 10 12.5 13.5 9" /><path d="M4 13.5v2.5h12v-2.5" /></svg>
								<span>PGN</span>
							</button>
							{#if pgnOpen}
								<div class="pgnpop" id="pgn-menu">
									<PgnActions {game} stack ondownload={() => (pgnOpen = false)} />
								</div>
							{/if}
						</div>
					{/if}
				</div>
				{#if game.reaction}
					<p class="mob-react" aria-live="polite">
						<span class="rtag mono">{game.reaction.tag}</span>{#if game.reaction.move}<span class="rmove mono">{game.reaction.move}</span>{/if}
						{game.reaction.text}
					</p>
				{/if}
				<div class="dockwrap"><Dock {game} /></div>
			{/if}
		{/if}
	</section>

	<aside class="side" aria-label="Game details">
		<div class="block">
			<div class="cap">Moves</div>
			{#if game.history.length}
				<MoveList history={game.history} startMoveNumber={game.startMoveNumber} startBlack={game.startBlack} />
				<PgnActions {game} />
			{:else}
				<p class="empty">No moves yet.</p>
			{/if}
		</div>

		{#if watching}
			<div class="block">
				<div class="cap">Matchup</div>
				<button class="pick" onclick={() => (game.sheet = 'matchup')}>
					<span>
						<span class="val">{game.watchWhite.name} vs {game.watchBlack.name}</span>
						<span class="sm2">Click to change universes</span>
					</span>
				</button>
			</div>
			<div class="block">
				<div class="cap">Pace</div>
				<div class="seg smseg" role="group" aria-label="Playback pace">
					{#each WATCH_SPEEDS as [ms, lbl] (ms)}
						<button class:on={game.watchSpeedMs === ms} aria-pressed={game.watchSpeedMs === ms} onclick={() => game.setWatchSpeed(ms)}>{lbl}</button>
					{/each}
				</div>
			</div>
			<div class="block">
				<div class="cap">Jump in</div>
				<div class="jumpbtns">
					<button class="secondary sm" onclick={() => game.takeOverFromWatch('white')} disabled={over || game.status !== 'ready'}>Play White</button>
					<button class="secondary sm" onclick={() => game.takeOverFromWatch('black')} disabled={over || game.status !== 'ready'}>Play Black</button>
				</div>
			</div>
		{:else}
			<div class="block">
				<div class="cap">Universe</div>
				<button class="pick upick" onclick={() => (game.sheet = 'universe')}>
					<span class="sidesys"><UniverseSystem constants={game.preset.constants} slug={game.preset.slug} name={game.preset.name} size="mini" /></span>
					<span><span class="val">{game.preset.name}</span><span class="sm2">{gamesText}</span></span>
				</button>
			</div>
			<div class="block">
				<div class="cap">Level</div>
				<button class="pick" onclick={() => (game.sheet = 'level')}>
					<span><span class="val">{game.level.name}</span><span class="sm2">{fmt(game.level.nodes)} positions per move</span></span>
				</button>
				<div class="strength">Strength at this level: not measured yet</div>
			</div>
			<div class="block">
				<button class="watch-side" onclick={() => (game.sheet = 'matchup')}>Watch two universes fight &rarr;</button>
			</div>
		{/if}
	</aside>
</main>

{#if !active}
	<Landing
		facts={data.facts}
		ready={game.status === 'ready'}
		generationUrl={data.facts.presets[0].file}
		onplay={playUniverse}
		onwatch={watchUniverses}
		onposition={playPosition}
	/>
{/if}

{#if game.sheet === 'new'}
	<Sheet title="New game" onclose={() => (game.sheet = null)}>
		<div class="two">
			<button class="primary big" onclick={() => game.start('white')}>Play White</button>
			<button class="secondary big" onclick={() => game.start('black')}>Play Black</button>
		</div>
		<p class="fine">Starts from the beginning in {game.preset.name} ({game.level.name} level).</p>
		<button class="secondary big" onclick={() => (game.sheet = 'matchup')}>Watch two universes fight</button>
	</Sheet>
{:else if game.sheet === 'matchup'}
	<Sheet title="Watch two universes fight" onclose={() => (game.sheet = null)}>
		{#if watching}
			<div class="cap">Current fight: {game.watchWhite.name} vs {game.watchBlack.name}</div>
			<div class="seg smseg" role="group" aria-label="Playback pace">
				{#each WATCH_SPEEDS as [ms, lbl] (ms)}
					<button class:on={game.watchSpeedMs === ms} aria-pressed={game.watchSpeedMs === ms} onclick={() => game.setWatchSpeed(ms)}>{lbl}</button>
				{/each}
			</div>
			<div class="two">
				<button class="secondary sm" onclick={() => game.takeOverFromWatch('white')} disabled={over || game.status !== 'ready'}>Jump in: White</button>
				<button class="secondary sm" onclick={() => game.takeOverFromWatch('black')} disabled={over || game.status !== 'ready'}>Jump in: Black</button>
			</div>
			<div class="two">
				<button class="secondary sm" onclick={() => game.swapWatchSides()}>Swap colours</button>
				<button class="secondary sm" onclick={() => game.startWatch()}>Restart fight</button>
			</div>
		{:else}
			<p class="fine">Each side runs in its own browser engine under its own physical laws. Watch the field and Mass / Space / Exposure bars swing live.</p>
		{/if}
		<div class="cap">Featured fights</div>
		<div class="fight-list">
			{#each FEATURED_FIGHTS as f (f.w + f.b)}
				{@const pw = game.presetBySlug(f.w)}
				{@const pb = game.presetBySlug(f.b)}
				<button class="opt" onclick={() => game.startWatch(f.w, f.b)}>
					<span class="opthead"><span class="optname">{pw.name} vs {pb.name}</span><span class="games">Watch &rarr;</span></span>
					<span class="optlabel">{f.note}</span>
				</button>
			{/each}
		</div>
		<div class="cap">Custom pairing</div>
		<div class="pair-pick">
			<label class="selcol">
				<span>White</span>
				<select bind:value={pickWhite}>
					{#each data.facts.presets as p (p.slug)}<option value={p.slug}>{p.name}</option>{/each}
				</select>
			</label>
			<label class="selcol">
				<span>Black</span>
				<select bind:value={pickBlack}>
					{#each data.facts.presets as p (p.slug)}<option value={p.slug}>{p.name}</option>{/each}
				</select>
			</label>
		</div>
		<button class="primary big" onclick={() => game.startWatch(pickWhite, pickBlack)}>Start live fight</button>
	</Sheet>
{:else if game.sheet === 'universe'}
	<Sheet title="Universe" onclose={() => (game.sheet = null)}>
		<p class="fine">Each universe is one set of constants. Switching starts a new game.</p>
		{#each data.facts.presets as p (p.slug)}
			{@const d = diffLines(p)}
			{@const sel = p.slug === game.presetSlug}
			<button class="opt uopt" class:sel aria-pressed={sel} onclick={() => game.setPreset(p.slug)}>
				<span class="usys"><UniverseSystem constants={p.constants} slug={p.slug} name={p.name} size="mini" /></span>
				<span class="utext">
					<span class="opthead"><span class="optname">{p.name}</span><span class="games num">{gamesOf(p)}</span></span>
					<span class="optlabel">{p.label}</span>
					{#if d.lines.length || d.more}
						<span class="diffs">
							{#each d.lines as l (l)}<span>{l}</span>{/each}
							{#if d.more}<span class="more">{d.more} other {d.more === 1 ? 'constant differs' : 'constants differ'}</span>{/if}
						</span>
					{/if}
				</span>
			</button>
		{/each}
		<button class="disclose" aria-expanded={showConstants} onclick={() => (showConstants = !showConstants)}>
			<span aria-hidden="true">{showConstants ? '−' : '+'}</span> Constants of {game.preset.name}
		</button>
		{#if showConstants}<ConstantsPlate preset={game.preset} />{/if}
	</Sheet>
{:else if game.sheet === 'level'}
	<Sheet title="Level" onclose={() => (game.sheet = null)}>
		<p class="fine">A level is a fixed number of positions Kepler looks at per move, so the same level gives the same move on every device.</p>
		{#each data.facts.levels as l (l.id)}
			<button class="opt" class:sel={l.id === game.levelId} aria-pressed={l.id === game.levelId} onclick={() => game.setLevel(l.id)}>
				<span class="opthead"><span class="optname">{l.name}</span><span class="num nodes">{fmt(l.nodes)}</span></span>
				<span class="scale" aria-hidden="true"><span style:width="{(l.nodes / maxNodes) * 100}%"></span></span>
				<span class="optlabel">Positions per move, about {l.about} on a phone.</span>
			</button>
		{/each}
		<p class="fine">Strength at this level: not measured yet.</p>
	</Sheet>
{:else if game.sheet === 'more'}
	<Sheet title="More" onclose={() => (game.sheet = null)}>
		<div class="cap">Field layer</div>
		<div class="seg" role="group" aria-label="Field layer">
			{#each FIELD_MODES as [m, name] (m)}
				<button class:on={game.fieldMode === m} aria-pressed={game.fieldMode === m} onclick={() => game.setField(m)}>{name}</button>
			{/each}
		</div>
		<FieldLegend mode={game.fieldMode} c={game.preset.constants.c} />
		<div class="two">
			<button class="secondary big" onclick={() => game.flip()}>Flip board</button>
			<button class="secondary big" onclick={() => (game.sheet = 'universe')}>Universe</button>
		</div>
		<div class="two">
			<button class="secondary big" onclick={() => (game.sheet = 'level')}>Level: {game.level.name}</button>
			<button class="secondary big" onclick={() => (game.sheet = 'matchup')}>Watch fight</button>
		</div>
		{#if game.history.length}
			<div class="cap">Save this game</div>
			<PgnActions {game} />
		{/if}
	</Sheet>
{/if}

<style>
	.stage {
		display: flex;
		flex-direction: column;
		gap: 20px;
		padding: 24px var(--gutter) 44px;
		max-width: 1280px;
		margin: 0 auto;
	}

	/* ---- hero column (phone first) ---- */
	.hero-col {
		order: 1;
		display: flex;
		flex-direction: column;
		gap: 16px;
		min-width: 0;
	}
	.h1 {
		margin: 0;
		font-size: clamp(34px, 9.2vw, 46px);
		font-weight: 300;
		letter-spacing: -0.035em;
		line-height: 1.04;
		text-wrap: balance;
		overflow-wrap: anywhere;
	}
	.sub {
		margin: 0;
		font-size: 16px;
		line-height: 1.55;
		color: var(--ink-2);
		max-width: 36em;
	}
	.cta {
		display: flex;
		gap: 10px;
		margin-top: 4px;
	}
	.watch-cta {
		align-self: flex-start;
		display: inline-flex;
		align-items: center;
		gap: 8px;
		min-height: 44px;
		padding: 0 4px;
		border: none;
		background: none;
		color: var(--accent);
		font-size: 15px;
		font-weight: 500;
		white-space: nowrap;
	}
	.watch-cta:hover:not(:disabled) {
		text-decoration: underline;
		text-underline-offset: 4px;
	}
	.wdot {
		width: 8px;
		height: 8px;
		border-radius: 50%;
		background: var(--accent);
	}
	.hero-proof {
		display: flex;
		flex-wrap: wrap;
		gap: 4px 10px;
		padding-top: 12px;
		border-top: 1px solid var(--line);
		font-size: 12px;
		color: var(--muted);
	}
	.center {
		order: 2;
	}
	.view,
	.side {
		display: none;
	}

	/* ---- buttons ---- */
	.primary,
	.secondary {
		min-height: 50px;
		padding: 0 24px;
		font-size: 15.5px;
		font-weight: 500;
		border-radius: var(--radius-pill);
		border: 1px solid var(--ink);
		white-space: nowrap;
		transition:
			background-color 0.15s,
			border-color 0.15s;
	}
	.primary:focus-visible,
	.secondary:focus-visible {
		outline-offset: 3px;
	}
	.cta button {
		flex: 1 1 0;
	}
	.primary {
		background: var(--ink);
		color: var(--on-ink);
	}
	.primary:hover:not(:disabled) {
		background: var(--ink-2);
	}
	.secondary {
		background: var(--card);
		border-color: var(--line-strong);
		color: var(--ink);
	}
	.secondary:hover:not(:disabled) {
		border-color: var(--ink);
	}
	button:disabled {
		opacity: 0.5;
		cursor: default;
	}
	.sm {
		min-height: 40px;
		padding: 0 16px;
		font-size: 14px;
	}
	.big {
		width: 100%;
	}
	.two {
		display: flex;
		gap: 10px;
	}
	.two > * {
		flex: 1 1 0;
		padding: 0 12px;
	}

	/* ---- the centre column ---- */
	.center {
		--board: 100%;
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 8px;
		min-width: 0;
	}
	.boardwrap {
		position: relative;
		width: var(--board);
	}
	.stage[data-mode='rest'] .boardwrap :global(.board) {
		box-shadow:
			0 0 0 1px var(--board-edge),
			var(--shadow-card);
	}
	.row {
		width: var(--board);
		display: flex;
		justify-content: space-between;
		align-items: center;
		gap: 8px;
		height: 34px;
		overflow: hidden;
	}
	.row.hide {
		display: none;
	}
	.who {
		display: inline-flex;
		align-items: center;
		gap: 7px;
		font-weight: 500;
		font-size: var(--t-md);
		white-space: nowrap;
	}
	.swatch {
		width: 10px;
		height: 10px;
		border-radius: 50%;
		border: 1.5px solid var(--line-strong);
		flex: none;
	}
	.swatch.white {
		background: var(--piece-w-fill);
		border-color: var(--piece-w-ink);
	}
	.swatch.black {
		background: var(--piece-b-fill);
		border-color: var(--piece-b-edge);
	}
	.status {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		margin-left: 6px;
		font-size: var(--t-xs);
		font-weight: 500;
		color: var(--muted);
		font-variant-numeric: tabular-nums;
	}
	.status.accent {
		color: var(--accent);
	}
	.pip {
		width: 6px;
		height: 6px;
		background: var(--accent);
		border-radius: 50%;
		animation: breathe 1.2s ease-in-out infinite;
	}
	@keyframes breathe {
		50% {
			opacity: 0.25;
		}
	}
	@media (prefers-reduced-motion: reduce) {
		.pip {
			animation: none;
		}
	}
	.restbar {
		width: var(--board);
		display: flex;
		align-items: center;
		justify-content: space-between;
		flex-wrap: wrap;
		gap: 8px 12px;
		margin-top: 4px;
	}
	.vkey {
		font-size: var(--t-xs);
		color: var(--muted);
		line-height: 1.4;
	}
	.vision-chip {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		min-height: 34px;
		padding: 0 12px;
		border-radius: var(--radius-pill);
		border: 1px solid var(--line-strong);
		background: var(--card);
		color: var(--ink-2);
		font-size: 12.5px;
		font-weight: 500;
		white-space: nowrap;
		transition:
			background-color 0.15s,
			border-color 0.15s,
			color 0.15s;
	}
	.vision-chip:hover {
		border-color: var(--ink);
		color: var(--ink);
	}
	.vision-chip.on {
		background: var(--accent);
		border-color: var(--accent);
		color: var(--on-accent);
	}
	.figure {
		width: var(--board);
		margin-top: 6px;
		padding-top: 8px;
		border-top: 1px solid var(--line);
	}
	.line {
		width: var(--board);
		min-height: 60px;
		padding-top: 8px;
		border-top: 1px solid var(--line);
		font-size: 14.5px;
		line-height: 1.45;
		color: var(--ink-2);
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		align-content: center;
		gap: 4px 12px;
	}
	.meta2 {
		margin-right: 6px;
		font-weight: 500;
		color: var(--accent);
	}
	.muted {
		color: var(--muted);
	}
	.over {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: 10px 12px;
		width: 100%;
		padding: 12px 14px;
		border-radius: var(--radius-card-sm);
		background: var(--card);
		border: 1px solid var(--line);
		color: var(--ink);
	}
	.res {
		display: flex;
		flex-direction: column;
		gap: 2px;
	}
	.res strong {
		font-size: var(--t-lg);
		font-weight: 500;
	}
	.res .num {
		font-size: var(--t-xs);
	}
	.overpgn {
		order: 3;
		flex: 1 0 100%;
		margin-top: -6px;
	}
	.overbtns {
		display: flex;
		gap: 8px;
	}
	.strip {
		width: var(--board);
		min-height: 26px;
		display: flex;
		align-items: center;
		gap: 12px;
	}
	.mob-react {
		width: var(--board);
		margin: 0;
		padding: 7px 10px;
		border-radius: 8px;
		background: var(--soft);
		font-size: 12px;
		line-height: 1.4;
		color: var(--ink-2);
	}
	.mob-react .rtag {
		display: inline-block;
		margin-right: 5px;
		font-size: 10.5px;
		font-weight: 500;
		text-transform: uppercase;
		letter-spacing: 0.04em;
		color: var(--accent);
	}
	.mob-react .rmove {
		display: inline-block;
		margin-right: 5px;
		font-size: 11px;
		color: var(--muted);
	}

	.promo {
		position: absolute;
		left: 50%;
		top: 50%;
		transform: translate(-50%, -50%);
		display: flex;
		gap: 6px;
		padding: 8px;
		background: var(--card);
		border: 1px solid var(--line);
		border-radius: var(--radius-card-sm);
		box-shadow: var(--shadow-card);
	}
	.promo button {
		width: 56px;
		height: 56px;
		display: grid;
		place-items: center;
		background: var(--soft);
		border: none;
		border-radius: 12px;
	}
	.promo button:hover {
		background: var(--line);
	}

	.card {
		background: var(--card);
		border-radius: var(--radius-card);
		box-shadow: var(--shadow-card);
		padding: 24px;
	}
	.note h2 {
		margin: 0 0 8px;
		font-size: 20px;
	}
	.note p {
		margin: 0 0 12px;
		color: var(--ink-2);
	}

	/* ---- sheets ---- */
	.fine {
		margin: 0;
		font-size: 13px;
		line-height: 1.5;
		color: var(--muted);
	}
	.fight-list {
		display: flex;
		flex-direction: column;
		gap: 8px;
	}
	.pair-pick {
		display: grid;
		grid-template-columns: 1fr 1fr;
		gap: 10px;
	}
	.selcol {
		display: flex;
		flex-direction: column;
		gap: 5px;
		font-size: var(--t-xs);
		font-weight: 500;
		color: var(--muted);
	}
	.selcol select {
		min-height: 44px;
		padding: 0 10px;
		border-radius: var(--radius-card-sm);
		border: 1px solid var(--line-strong);
		background: var(--card);
		color: var(--ink);
		font: inherit;
		font-size: 14px;
	}
	.opt {
		display: flex;
		flex-direction: column;
		align-items: stretch;
		gap: 6px;
		width: 100%;
		min-height: var(--tap);
		padding: 14px 16px;
		text-align: left;
		background: var(--card);
		border: 1px solid var(--line);
		border-radius: var(--radius-card-sm);
		transition: border-color 0.15s;
	}
	.opt:hover {
		border-color: var(--ink);
	}
	.opt.sel {
		border-color: var(--accent);
		box-shadow: inset 0 0 0 1px var(--accent);
	}
	.opthead {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 12px;
	}
	.optname {
		font-weight: 500;
		font-size: 15px;
	}
	.optlabel {
		font-size: 13px;
		color: var(--ink-2);
		line-height: 1.45;
	}
	.uopt {
		flex-direction: row;
		align-items: flex-start;
		gap: 14px;
	}
	.usys {
		flex: none;
		width: 120px;
		padding-top: 2px;
	}
	.utext {
		display: flex;
		flex-direction: column;
		gap: 4px;
		min-width: 0;
		flex: 1 1 auto;
	}
	.uopt .opthead {
		flex-wrap: wrap;
		gap: 0 12px;
	}
	.games {
		font-size: var(--t-xs);
		color: var(--muted);
		white-space: nowrap;
	}
	.diffs {
		display: flex;
		flex-direction: column;
		gap: 2px;
		margin-top: 4px;
		padding-top: 6px;
		border-top: 1px dashed var(--line-strong);
		font-size: var(--t-xs);
		line-height: 1.5;
		color: var(--ink);
		font-family: var(--font-mono);
	}
	.diffs .more {
		color: var(--muted);
	}
	.disclose {
		align-self: flex-start;
		min-height: var(--tap);
		padding: 0 4px;
		border: none;
		background: none;
		font-size: var(--t-sm);
		color: var(--accent);
	}
	.disclose span {
		display: inline-block;
		width: 1em;
		font-family: var(--font-mono);
	}
	.nodes {
		font-size: 13px;
		color: var(--ink-2);
	}
	.scale {
		display: block;
		height: 4px;
		border-radius: 2px;
		background: var(--soft);
		overflow: hidden;
	}
	.scale span {
		display: block;
		height: 100%;
		min-width: 3px;
		background: var(--ink);
	}
	.opt.sel .scale span {
		background: var(--accent);
	}
	.seg {
		display: flex;
		gap: 2px;
		padding: 3px;
		border-radius: var(--radius-pill);
		background: var(--soft);
	}
	.seg button {
		flex: 1 1 0;
		min-height: 42px;
		border: none;
		border-radius: var(--radius-pill);
		background: none;
		font-size: 14px;
	}
	.smseg button {
		min-height: 34px;
		font-size: 12.5px;
	}
	.seg button.on {
		background: var(--card);
		box-shadow: var(--shadow-soft);
		font-weight: 500;
	}

	.cap {
		font-size: var(--t-xs);
		font-weight: 500;
		color: var(--muted);
	}
	.vlegend {
		margin: 0;
		font-size: var(--t-xs);
		line-height: 1.5;
		color: var(--muted);
	}

	/* ---- play / watch layout, phone ---- */
	.stage[data-mode='play'] .hero-col {
		display: none;
	}
	.stage[data-mode='play'] {
		gap: 8px;
		padding-top: 10px;
		padding-bottom: calc(74px + env(safe-area-inset-bottom));
		overflow-anchor: none;
	}
	.stage[data-mode='play'] .view {
		order: 0;
		display: flex;
		flex-direction: column;
		gap: 4px;
	}
	.viewhead {
		display: flex;
		justify-content: space-between;
		align-items: center;
		width: 100%;
	}
	.stage[data-mode='play'] .center {
		--board: 100%;
	}
	@media (max-width: 559px) {
		.stage[data-mode='play'] .boardwrap {
			width: calc(100% + 2 * var(--gutter));
		}
		.stage[data-mode='play'] .boardwrap :global(.board) {
			border-radius: 0;
			border-left: none;
			border-right: none;
		}
	}
	@media (min-width: 560px) {
		.stage[data-mode='play'] .center {
			--board: min(100%, max(260px, calc(100dvh - 380px)));
		}
	}
	@media (max-width: 899px) {
		.stage[data-mode='play'] {
			min-height: calc(100dvh - 57px);
			justify-content: flex-start;
		}
	}
	.view .viewnum {
		display: flex;
		flex-direction: column;
		gap: 2px;
	}
	.view .num {
		font-size: 30px;
		font-weight: 300;
		transition: color 0.3s var(--ease);
		letter-spacing: -0.035em;
		line-height: 1;
		font-variant-numeric: tabular-nums;
	}
	.view .meta {
		text-align: right;
		font-size: var(--t-xs);
		color: var(--muted);
		line-height: 1.5;
		background: none;
		border: none;
		padding: 4px 0;
		min-height: var(--tap);
	}
	.view .meta:hover {
		color: var(--accent);
	}
	.view .legendcol {
		display: none;
	}
	.stripmoves {
		flex: 1 1 auto;
		min-width: 0;
	}
	.pgnmenu {
		position: relative;
		flex: none;
	}
	.pgnbtn {
		display: flex;
		align-items: center;
		gap: 5px;
		min-height: var(--tap);
		margin: -9px -6px -9px 0;
		padding: 0 6px 0 8px;
		border: none;
		border-radius: 8px;
		background: none;
		font-size: var(--t-xs);
		font-weight: 500;
		color: var(--muted);
	}
	.pgnbtn svg {
		width: 15px;
		height: 15px;
		fill: none;
		stroke: currentColor;
		stroke-width: 1.4;
		stroke-linecap: round;
		stroke-linejoin: round;
	}
	.pgnbtn:hover,
	.pgnbtn[aria-expanded='true'] {
		color: var(--ink);
	}
	.pgnpop {
		position: absolute;
		bottom: calc(100% + 6px);
		right: 0;
		z-index: 20;
		padding: 4px 0;
		background: var(--card);
		border: 1px solid var(--line);
		border-radius: var(--radius-card-sm);
		box-shadow: var(--shadow-card);
	}
	.dockwrap {
		position: fixed;
		left: 0;
		right: 0;
		bottom: 0;
		z-index: 10;
	}

	/* ---- desktop ---- */
	@media (min-width: 900px) {
		.stage {
			padding: 36px 48px 56px;
		}
		.stage[data-mode='rest'] {
			display: grid;
			grid-template-columns: minmax(0, 1fr) auto;
			column-gap: 64px;
			align-items: center;
			min-height: calc(100dvh - 57px);
		}
		.stage[data-mode='rest'] .hero-col {
			gap: 20px;
			max-width: 520px;
		}
		.stage[data-mode='rest'] .h1 {
			font-size: clamp(48px, 5vw, 68px);
			letter-spacing: -0.04em;
			line-height: 1.02;
		}
		.stage[data-mode='rest'] .sub {
			font-size: 18px;
			line-height: 1.55;
		}
		.stage[data-mode='rest'] .cta button {
			flex: none;
			min-width: 154px;
		}
		.stage[data-mode='rest'] .center {
			--board: min(468px, calc(100dvh - 300px));
		}

		.stage[data-mode='play'] {
			--side-w: clamp(180px, 18vw, 244px);
			--bw: min(580px, max(320px, calc(100dvh - 316px)), calc(100vw - 2 * var(--side-w) - 128px));
			display: grid;
			grid-template-columns: var(--side-w) var(--bw) var(--side-w);
			justify-content: center;
			column-gap: clamp(20px, 3.6vw, 44px);
			align-items: start;
			padding: 18px 32px 24px;
		}
		.stage[data-mode='play'] .view {
			order: 0;
			align-items: flex-start;
			gap: 10px;
			padding-top: 38px;
		}
		.stage[data-mode='play'] .center {
			order: 1;
			--board: 100%;
			width: var(--bw);
		}
		.stage[data-mode='play'] .side {
			order: 2;
			display: flex;
			flex-direction: column;
			gap: 22px;
			padding-top: 38px;
			font-size: 13px;
		}
		.view .meta {
			display: none;
		}
		.view .num {
			font-size: 56px;
		}
		.view .viewnum {
			gap: 6px;
			padding-bottom: 18px;
			border-bottom: 1px solid var(--line);
			width: 100%;
		}
		.view .legendcol {
			display: flex;
			flex-direction: column;
			gap: 8px;
			margin-top: 12px;
		}
		.side .block {
			display: flex;
			flex-direction: column;
			gap: 8px;
		}
		.side .empty {
			margin: 0;
			color: var(--muted);
		}
		.pick {
			display: flex;
			align-items: center;
			gap: 12px;
			margin: 0 -10px;
			padding: 8px 10px;
			min-height: var(--tap);
			border: 1px solid transparent;
			border-radius: 12px;
			background: none;
			text-align: left;
		}
		.pick:hover {
			border-color: var(--line-strong);
			background: var(--card);
		}
		.pick > span {
			display: flex;
			flex-direction: column;
		}
		.upick {
			flex-direction: column;
			align-items: flex-start;
			gap: 6px;
		}
		.pick > .sidesys {
			display: block;
			width: 150px;
		}
		.side .val {
			font-size: 15px;
			font-weight: 500;
		}
		.sm2 {
			font-size: 12px;
			color: var(--muted);
		}
		.side .strength {
			font-size: 12px;
			color: var(--muted);
		}
		.jumpbtns {
			display: flex;
			gap: 8px;
		}
		.jumpbtns button {
			flex: 1 1 0;
			padding: 0 10px;
			font-size: 13px;
		}
		.watch-side {
			align-self: flex-start;
			padding: 4px 0;
			border: none;
			background: none;
			color: var(--accent);
			font-size: 13px;
			font-weight: 500;
			text-align: left;
		}
		.watch-side:hover {
			text-decoration: underline;
		}
		.strip,
		.mob-react {
			display: none;
		}
		.line {
			justify-content: center;
			text-align: center;
			font-size: 14.5px;
		}
		.over {
			text-align: left;
		}
		.dockwrap {
			position: static;
			margin-top: 6px;
		}
		.stage[data-mode='play'] {
			padding-bottom: 24px;
		}
	}
</style>
