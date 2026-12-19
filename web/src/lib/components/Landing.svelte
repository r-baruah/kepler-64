<script lang="ts">
	import { onDestroy } from 'svelte';
	import Board from '$lib/components/Board.svelte';
	import PhysicsPlate from '$lib/components/PhysicsPlate.svelte';
	import Sheet from '$lib/components/Sheet.svelte';
	import StarIcon from '$lib/components/StarIcon.svelte';
	import UniverseSystem from '$lib/components/UniverseSystem.svelte';
	import { parsePlacement, sanFor, sqIndex } from '$lib/chess';
	import { EngineClient } from '$lib/engine/client';
	import { pinScroll } from '$lib/pinscroll';
	import { reveal } from '$lib/reveal';
	import type { Breakdown, LedgerCard, SiteFacts } from '$lib/types';

	interface Props {
		facts: SiteFacts;
		/** True once the page's own engine has loaded; the demo boards then ask the engine for their numbers. */
		ready: boolean;
		/** Home's generation file, loaded by the demo engine. */
		generationUrl: string;
		/** Start a game in this universe. */
		onplay: (slug: string) => void;
		/** Watch two universes fight live on the board. */
		onwatch: (whiteSlug: string, blackSlug: string) => void;
		/** Load a specific board position (FEN) and play it. */
		onposition: (fen: string, slug?: string) => void;
	}
	let { facts, ready, generationUrl, onplay, onwatch, onposition }: Props = $props();

	const landing = $derived(facts.landing);
	const home = $derived(facts.presets[0]);
	const fmt = (n: number) => n.toLocaleString('en-US');

	// ---- 1. worked example: a rook stops at its own pawn ------------------------------
	const SHOWN_FEN = '8/8/8/8/3P4/8/3R4/8 w - - 0 1';
	const DEMO_FEN = 'K6k/8/8/8/3P4/8/3R4/8 w - - 0 1';
	const FIELD_FEN = 'k7/8/8/8/5b2/2N5/8/7K w - - 0 1';
	const ROOK_SQ = sqIndex('d2');
	const demoPlacement = parsePlacement(SHOWN_FEN);
	let hop1 = $state.raw<number[] | null>(null);
	let plateField = $state.raw<Breakdown['field'] | null>(null);
	const cones = $derived(hop1 ? { origin: ROOK_SQ, hop1, hop2: [] } : null);
	let demoClient: EngineClient | null = null;
	let demoStarted = false;

	$effect(() => {
		if (!ready || demoStarted) return;
		demoStarted = true;
		void (async () => {
			try {
				const res = await fetch(generationUrl);
				if (!res.ok) return;
				const client = new EngineClient();
				demoClient = client;
				await client.start(await res.text());
				const snap = await client.reset(DEMO_FEN, []);
				const rook = snap.breakdown.pieces.find((p) => p.square === 'd2');
				if (rook) hop1 = rook.hops[0].map(sqIndex);
				plateField = (await client.reset(FIELD_FEN, [])).breakdown.field;
				client.stop();
			} catch (e) {
				console.warn('landing demo', e);
			}
		})();
	});
	onDestroy(() => demoClient?.stop());

	// ---- 2. findings & curves ---------------------------------------------------------
	const ablation = $derived(landing.ablation);
	const proof = $derived(landing.proof);
	const extMatch = $derived(landing.externalMatch);
	const sigmaCurve = $derived(landing.sigmaCurve);
	const behavior = $derived(landing.behavior);
	const grandmaster = $derived(landing.grandmaster);
	const roundRobin = $derived(landing.roundRobin);
	const endgameCheck = $derived(landing.endgameCheck);

	// SVG coordinates for the 12,000-game Gauss's law phase curve with generous top padding so "Home" never clips.
	const curvePts = $derived(
		sigmaCurve.points.map((p) => ({
			...p,
			x: 46 + p.sigma * 432,
			y: 36 + ((10 - p.elo) / 380) * 114
		}))
	);
	const curvePath = $derived(curvePts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' '));

	const genesis = $derived(facts.presets.find((p) => p.slug === 'equal-start'));
	const learned = $derived(genesis ? [1, genesis.constants.m_b / genesis.constants.m_n, genesis.constants.m_r / genesis.constants.m_n, genesis.constants.m_q / genesis.constants.m_n] : null);
	const TRADITIONAL = [1, 1, 5 / 3, 3];
	const ratio = (xs: number[]) => xs.map((x) => x.toFixed(2).replace(/\.?0+$/, '')).join(' : ');
	const BAR_MAX = 3.2;

	// ---- 3. ledger & universes --------------------------------------------------------
	const BADGE: Record<LedgerCard['verdict'], string> = { kept: 'Kept', back: 'Came back', rejected: 'Rejected', 'rejected-twice': 'Rejected twice' };
	const kept = $derived(landing.ledger.filter((c) => c.universes.length === 0));
	const presetBy = $derived(Object.fromEntries(facts.presets.map((p) => [p.slug, p])));
	const REJECTED_SLUGS = ['accretion', 'strong-roche', 'tidal-load'] as const;
	const BROKEN_SLUGS = ['antigravity', 'equal-mass', 'vacuum', 'short-light'] as const;
	const rejectedUniverses = $derived(REJECTED_SLUGS.map((s) => presetBy[s]).filter(Boolean));
	const brokenUniverses = $derived(BROKEN_SLUGS.map((s) => presetBy[s]).filter(Boolean));

	const SHORT_TAG: Record<string, string> = {
		accretion: 'Captures absorb victim weight',
		'strong-roche': 'King breaking-point turned up',
		'tidal-load': 'Enemy pull drags on the king',
		antigravity: 'Held space flipped negative',
		'equal-mass': 'N = B = R = Q = 4.43 pawns',
		vacuum: 'Flux spreading turned off (σ = 0)',
		'short-light': 'Light speed cut to 1 move (c = 1)'
	};

	const cases = $derived(
		landing.cases.map((c) => ({
			...c,
			placement: parsePlacement(c.fen),
			homeSan: sanFor(c.fen, c.homeMove, [c.homeMove]),
			otherSan: sanFor(c.fen, c.otherMove, [c.otherMove]),
			lastMove: { from: sqIndex(c.otherMove.slice(0, 2)), to: sqIndex(c.otherMove.slice(2, 4)) }
		}))
	);

	const RABBIT_HOLES = [
		{ title: 'King safety', note: 'Enemy pull predicts mate (AUC 0.93), yet both king laws lost games. Why?' },
		{ title: 'Translucent pieces', note: 'Let a fraction of pull pass through blockers — do pins and skewers emerge?' },
		{ title: 'Chess960', note: 'Randomize the starting row. Does pure move-space widen its edge?' },
		{ title: 'Friendly repulsion', note: 'Make same-colour pieces push apart slightly to stop crowded early queens.' },
		{ title: 'Piece momentum', note: 'Give moving pieces inertia so quiet endgames stop shuffling.' }
	] as const;

	// ---- 4. cite ----------------------------------------------------------------------
	let citeOpen = $state(false);
	let copied = $state(false);
	async function copyCite() {
		try {
			await navigator.clipboard.writeText(facts.cite.bibtex);
			copied = true;
			setTimeout(() => (copied = false), 1800);
		} catch {
			copied = false;
		}
	}
</script>

<div class="landing">
	<!-- 1. How it works -->
	<section class="sec" id="how" use:reveal>
		<div class="pin" use:pinScroll>
			<div class="pinbox" data-pin-box>
				<header class="head">
					<h2>Real astrophysics failed. Move-space worked.</h2>
					<p class="lede">
						Version 0 tried straight-line gravity and changed <strong>0 of 120 moves</strong>. Version 1 measures distance in legal moves instead: pull runs along move lines, stops at the first blocker, and fades out past two moves.
					</p>
				</header>
				<PhysicsPlate constants={home.constants} field={plateField} />
			</div>
		</div>
		<figure class="example">
			<div class="exboard">
				<Board
					placement={demoPlacement}
					bottom="white"
					field={null}
					{cones}
					lastMove={null}
					selected={null}
					targets={new Map()}
					label="A white rook on d2 behind its own pawn on d4. The squares the rook pulls on are highlighted."
					onselectown={() => false}
					ontap={() => {}}
					onmove={() => {}}
				/>
			</div>
			<figcaption><span class="mono k">Worked example</span> The rook pulls up to its own pawn, and no further.</figcaption>
		</figure>
		<p class="namenote">Named after Johannes Kepler, who derived planetary laws from observations. Kepler-64 measures its ten constants from its own games.</p>
	</section>

	<!-- 2. Findings -->
	<section class="sec" id="inside" use:reveal>
		<header class="head">
			<h2>What emerged from ten numbers.</h2>
			<p class="lede">We let the universe play itself until its ten constants settled — then looked at the chess that came out.</p>
		</header>

		<ul class="map">
			<li>
				<span class="idea">Mobility</span>
				<svg class="fig" width="36" height="36" viewBox="0 0 28 28" aria-hidden="true"
					><rect x="2" y="2" width="24" height="24" rx="2" class="g" /><path d="M2 10h24M2 18h24M10 2v24M18 2v24" class="g" /><rect x="10" y="10" width="8" height="8" class="o" /><path d="M14 14h12M14 14V2M14 14H2M14 14v12" class="r" /></svg
				>
				<span class="phys">Open lines reach more squares, so active pieces pull on more of the board.</span>
			</li>
			<li>
				<span class="idea">Space &amp; the centre</span>
				<svg class="fig" width="36" height="36" viewBox="0 0 28 28" aria-hidden="true"
					><rect x="2" y="15" width="24" height="11" class="w" /><rect x="2" y="2" width="24" height="13" class="k" /><rect x="2" y="2" width="24" height="24" rx="2" class="g" /><path d="M2 10h24M2 18h24M10 2v24M18 2v24" class="g" /></svg
				>
				<span class="phys">Each square leans toward the stronger pull. On move 1, physics ranks <span class="mono">e3, e4, d4</span> first and <span class="mono">a3, h3, Na3</span> last.</span>
			</li>
			<li>
				<span class="idea">Defended &amp; hanging pieces</span>
				<svg class="fig" width="36" height="36" viewBox="0 0 28 28" aria-hidden="true"
					><circle cx="14" cy="14" r="4" class="b" /><path d="M2 14h6M5 11l3 3-3 3" class="r" /><path d="M26 6l-7 5M22 12l-3-1 1-3M26 22l-7-5M22 16l-3 1 1 3" class="e" /></svg
				>
				<span class="phys">A piece with more enemy pull on it than friendly support carries positive exposure energy.</span>
			</li>
			<li>
				<span class="idea">Bad bishops</span>
				<svg class="fig" width="36" height="36" viewBox="0 0 28 28" aria-hidden="true"
					><rect x="2" y="2" width="24" height="24" rx="2" class="g" /><path d="M6 22l6-6" class="r" /><path d="M12 16l10-10" class="r dim" /><circle cx="6" cy="22" r="2.6" class="b" /><rect x="11" y="12" width="5" height="5" rx="1" class="blk" /></svg
				>
				<span class="phys">Pull stops at the first blocker, so a bishop walled in by its own pawns shrinks to almost nothing.</span>
			</li>
			<li>
				<span class="idea">Piece values</span>
				{#if learned}
					<svg class="fig bars" width="60" height="36" viewBox="0 0 64 40" role="img" aria-label="Learned ratios {ratio(learned)} beside traditional {ratio(TRADITIONAL)}">
						{#each learned as r, i (i)}<rect x={i * 7} y={38 - (r / BAR_MAX) * 36} width="5" height={(r / BAR_MAX) * 36} class="lb" />{/each}
						{#each TRADITIONAL as r, i (i)}<rect x={34 + i * 7} y={38 - (r / BAR_MAX) * 36} width="5" height={(r / BAR_MAX) * 36} class="tb" />{/each}
					</svg>
					<span class="phys">Started all equal, self-play sorted them to <span class="mono">{ratio(learned)}</span> (traditional: <span class="mono">{ratio(TRADITIONAL)}</span>). Two independent seeds matched.</span>
				{/if}
			</li>
			<li class="open-row">
				<span class="idea">King safety</span>
				<svg class="fig" width="36" height="36" viewBox="0 0 28 28" aria-hidden="true"><circle cx="14" cy="14" r="9" class="g" stroke-dasharray="2 2" /><text x="14" y="18" text-anchor="middle" class="qm">?</text></svg>
				<span class="phys">Still unsolved. Both king laws failed the Ledger. <a href="https://github.com/r-baruah/kepler-64/blob/main/docs/v1/11_OPEN_PROBLEMS.md">Open problem 1</a></span>
			</li>
		</ul>

		<div class="obs">
			<div class="subhead mono">Field notes &middot; {behavior.gamesPerUniverse} self-play games per universe from move 1 (depth {behavior.depth})</div>
			<div class="obsgrid">
				<div class="ocard">
					<div class="onum">{behavior.home.castlingPct}% <span>vs {behavior.material.castlingPct}%</span></div>
					<div class="otitle">Castles on its own</div>
					<p>Prefers queenside (63 vs 46) because it swings the rook straight onto the central d-file.</p>
				</div>
				<div class="ocard">
					<div class="onum">{behavior.home.earlyQueenPct}% <span>vs {behavior.material.earlyQueenPct}%</span></div>
					<div class="otitle">Alien early queens</div>
					<p>Three in four sides move the queen by move 5 — at 7.4 ku, it floods the board with pull.</p>
				</div>
				<div class="ocard">
					<div class="onum">{behavior.antigravity.drawPct}% <span>draws</span></div>
					<div class="otitle">Pacifist Anti-Gravity</div>
					<p>Flip held space negative and it avoids the centre ({behavior.antigravity.centerPieces} pieces at move 10) and hides its queen.</p>
				</div>
				<div class="ocard">
					<div class="onum">{grandmaster.operaMatches}/{grandmaster.operaPlies} <span>({grandmaster.operaMatchPct}%)</span></div>
					<div class="otitle">Morphy's Opera Game</div>
					<p>Matched every move of Morphy's closing attack from <span class="mono">11.Bxb5+</span> and <span class="mono">13.Rxd7</span> to mate.</p>
				</div>
			</div>
		</div>

		<div class="evidence-pair">
			<div class="evcard proof-card">
				<div class="subhead mono">Physics vs. material &middot; identical depth-{ablation.depth} search</div>
				<div class="proof-top">
					<div class="big">+{ablation.elo}<span>Elo</span></div>
					<p class="proofline">
						Scores <strong>{ablation.scorePercent}%</strong> over {fmt(ablation.games)} games [{ablation.lo95}, +{ablation.hi95}].
					</p>
				</div>
				<div class="wdl" role="img" aria-label="{ablation.w} wins, {ablation.d} draws, {ablation.l} losses">
					<span class="w" style:flex-grow={ablation.w}></span><span class="d" style:flex-grow={ablation.d}></span><span class="l" style:flex-grow={ablation.l}></span>
				</div>
				<div class="wdlkeys mono" aria-hidden="true"><span>{fmt(ablation.w)} W</span><span>{fmt(ablation.d)} D</span><span>{fmt(ablation.l)} L</span></div>
				<p class="fine">
					Against full-strength {extMatch.shortName}: <strong>{extMatch.scorePercent}%</strong> (+{extMatch.eloDiff} Elo, {extMatch.games} games). On {proof.opponent} <span class="mono">UCI_Elo {proof.setting}</span>: {proof.scorePercent}% ({proof.w}W/{proof.d}D/{proof.l}L).
				</p>
				<button class="try" onclick={() => onplay(home.slug)}>Try beating it <span aria-hidden="true">&rarr;</span></button>
			</div>

			<div class="evcard curve-card">
				<div class="subhead mono">Gauss's law curve &middot; {fmt(sigmaCurve.totalGames)} games (depth {sigmaCurve.depth})</div>
				<div class="ct">Too little spreading breaks play. Exact conservation dilutes it.</div>
				<p class="cn">Sweeping spreading <span class="mono">&sigma;</span> from <span class="mono">0</span> (−343 Elo) to <span class="mono">1</span> (−125 Elo) peaks right where self-play landed (<span class="mono">&sigma; = {sigmaCurve.baselineSigma.toFixed(2)}</span>).</p>
				<svg class="curvesvg" viewBox="0 0 510 184" role="img" aria-label="Playing strength vs flux spreading sigma from 0 (-343 Elo) peaking at Home 0.58 (0 Elo) down to 1.0 (-125 Elo)">
					<line class="caxis" x1="46" y1="39" x2="478" y2="39" stroke-dasharray="3 3" />
					<line class="caxis" x1="46" y1="154" x2="478" y2="154" />
					<text class="clbl" x="38" y="43" text-anchor="end">0</text>
					<text class="clbl" x="38" y="99" text-anchor="end">&minus;200</text>
					<text class="clbl" x="38" y="156" text-anchor="end">&minus;360</text>
					<path class="cline" d={curvePath} />
					{#each curvePts as pt (pt.sigma)}
						<circle class="cpt" class:home={pt.baseline} cx={pt.x} cy={pt.y} r={pt.baseline ? 5 : 3.5} />
						<text class="clbl" x={pt.x} y="172" text-anchor="middle">{pt.baseline || Math.round(pt.sigma * 10) !== pt.sigma * 10 ? pt.sigma.toFixed(2) : pt.sigma.toFixed(1)}</text>
						{#if pt.baseline}
							<text class="cval home" x={pt.x} y={pt.y - 12} text-anchor="middle">Home ({pt.sigma.toFixed(2)})</text>
						{:else if pt.sigma === 0}
							<text class="cval" x={pt.x + 12} y={pt.y + 4} text-anchor="start">{Math.round(pt.elo)} Elo</text>
						{:else if pt.sigma === 1}
							<text class="cval" x={pt.x} y={pt.y + 18} text-anchor="end">{Math.round(pt.elo)} Elo</text>
						{/if}
					{/each}
				</svg>
			</div>
		</div>
	</section>

	<!-- 3. The Multiverse Round-Robin + The Empty-Board Check -->
	<section class="sec" id="multiverse" use:reveal>
		<header class="head">
			<h2>The Multiverse Round-Robin.</h2>
			<p class="lede">
				All ten universes played each other ({roundRobin.gamesPerMatchup} games per pair, {fmt(roundRobin.totalGames)} deterministic games at depth {roundRobin.depth}). Pick any row to play it — or watch it fight Home live.
			</p>
		</header>

		<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
		<div class="table-wrap" tabindex="0" role="region" aria-label="Multiverse Round-Robin standings">
			<table class="rr">
				<thead>
					<tr>
						<th scope="col">#</th>
						<th scope="col">Universe</th>
						<th scope="col">Score</th>
						<th scope="col">W / D / L</th>
						<th scope="col">vs. Home</th>
						<th scope="col" class="act-col">Try it</th>
					</tr>
				</thead>
				<tbody>
					{#each roundRobin.standings as row (row.slug)}
						<tr class:is-home={row.slug === 'champion'}>
							<td class="mono rk" data-label="Rank">{row.rank}</td>
							<th scope="row" class="uname-cell">
								<span>{row.name}</span>
							</th>
							<td class="score-cell" data-label="Score">
								<span class="mono sc-num">{row.scorePercent.toFixed(1)}%</span>
								<span class="sc-bar" aria-hidden="true"><span style:width="{row.scorePercent}%"></span></span>
							</td>
							<td class="mono wdl-cell" data-label="W / D / L">{row.w} / {row.d} / {row.l}</td>
							<td class="mono vh-cell" data-label="vs. Home">
								{#if row.vsHome}
									{row.vsHome.w}–{row.vsHome.d}–{row.vsHome.l} <span class="muted">({row.vsHome.scorePercent}%)</span>
								{:else}
									<span class="muted">Baseline</span>
								{/if}
							</td>
							<td class="act-cell" data-label="Actions">
								<button class="tbtn" onclick={() => onplay(row.slug)}>Play</button>
								{#if row.slug !== 'champion'}
									<button class="tbtn watch" onclick={() => onwatch('champion', row.slug)}>Watch vs Home</button>
								{:else}
									<button class="tbtn watch" onclick={() => onwatch('champion', 'antigravity')}>Watch live</button>
								{/if}
							</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>

		<div class="endgame-block">
			<div class="endgame-head">
				<h3>The empty-board check</h3>
				<p class="cn">
					When almost every piece is gone, does pull alone still convert classic endgames? Home solved <strong>{endgameCheck.passed} of {endgameCheck.total}</strong> at browser strength ({fmt(endgameCheck.nodesPerMove)} nodes/move) — including Bishop &amp; Knight mate and the Lucena bridge.
				</p>
			</div>
			<div class="eggrid">
				{#each endgameCheck.cases as c (c.id)}
					<article class="egcard">
						<div class="egtop">
							<span class="badge" class:back={c.passed} class:rejected={!c.passed}>{c.passed ? 'Solved' : 'Draw'}</span>
							<span class="mono egmoves">{c.movesCount} moves</span>
						</div>
						<div class="egname">{c.short}</div>
						<p class="egnote">
							{#if c.id === 'passed-pawn'}
								Promoted on move {c.promotedAtMove} (after wandering with the king until promotion entered search).
							{:else if c.id === 'lucena'}
								Opened <span class="mono">1.Rg1+</span> and <span class="mono">2.Rg4</span> (the 4th-rank bridge), won the rook for the pawn, and mated in {c.movesCount}.
							{:else if c.id === 'kp-opposition'}
								Found the quiet tempo <span class="mono">1.e4!</span> and converted to mate.
							{:else if c.id === 'bn-vs-k'}
								Herded the lone king into the corner and mated in {c.movesCount}.
							{:else}
								Cut off the 6th rank with <span class="mono">1.Ra6</span> and boxed the king in.
							{/if}
						</p>
						<button class="play smplay" onclick={() => onposition(c.fen, 'champion')}>Try position <span aria-hidden="true">&rarr;</span></button>
					</article>
				{/each}
			</div>
		</div>
	</section>

	<!-- 4. The Law Ledger & Alternate Universes -->
	<section class="sec" id="ledger" use:reveal>
		<header class="head">
			<h2>Every law had to earn its place.</h2>
			<p class="lede">Each candidate law played thousands of games against a copy without it. Rejected and broken laws stay playable below.</p>
		</header>

		<div class="keptrow">
			{#each kept as c (c.id)}
				<div class="kcard">
					<span class="badge {c.verdict}">{BADGE[c.verdict]}</span>
					<div class="ct">{c.title}</div>
					<div class="cn">{c.note}</div>
				</div>
			{/each}
		</div>

		<div class="uni-group">
			<div class="ughead">
				<span class="badge rejected">Rejected by the Ledger</span>
				<span class="cn">Home's constants with a cut astrophysical law switched back on.</span>
			</div>
			<div class="unigrid cols-3">
				{#each rejectedUniverses as p (p.slug)}
					<div class="uni">
						<UniverseSystem constants={p.constants} slug={p.slug} name={p.name} />
						<div class="unibody">
							<div class="uname">{p.name}</div>
							<div class="utag">{SHORT_TAG[p.slug] ?? p.label}</div>
						</div>
						<div class="unifoot">
							<button class="play" onclick={() => onplay(p.slug)}>Play <span aria-hidden="true">&rarr;</span></button>
							<button class="watch-mini" title="Watch {p.name} fight Home live" aria-label="Watch {p.name} fight Home live" onclick={() => onwatch('champion', p.slug)}>Watch</button>
						</div>
					</div>
				{/each}
			</div>
		</div>

		<div class="uni-group">
			<div class="ughead">
				<span class="badge rejected">Broken surviving laws</span>
				<span class="cn">One core rule flipped, equalised, or cut off — play them to feel what it was doing.</span>
			</div>
			<div class="unigrid cols-4">
				{#each brokenUniverses as p (p.slug)}
					<div class="uni">
						<UniverseSystem constants={p.constants} slug={p.slug} name={p.name} />
						<div class="unibody">
							<div class="uname">{p.name}</div>
							<div class="utag">{SHORT_TAG[p.slug] ?? p.label}</div>
						</div>
						<div class="unifoot">
							<button class="play" onclick={() => onplay(p.slug)}>Play <span aria-hidden="true">&rarr;</span></button>
							<button class="watch-mini" title="Watch {p.name} fight Home live" aria-label="Watch {p.name} fight Home live" onclick={() => onwatch('champion', p.slug)}>Watch</button>
						</div>
					</div>
				{/each}
			</div>
		</div>
	</section>

	<!-- 5. Broken laws on a real board -->
	<section class="sec" id="cases" use:reveal>
		<header class="head">
			<h2>How a bad law looks on a real board.</h2>
			<p class="lede">Three real positions where Home and a broken universe disagree — jump into any of them.</p>
		</header>
		<div class="casesgrid">
			{#each cases as c (c.id)}
				<article class="casecard">
					<div class="caseboard">
						<Board
							placement={c.placement}
							bottom={c.turn === 'w' ? 'white' : 'black'}
							field={null}
							cones={null}
							lastMove={c.lastMove}
							selected={null}
							targets={new Map()}
							label="{c.universeName} plays {c.otherMove} instead of Home's {c.homeMove}"
							onselectown={() => false}
							ontap={() => {}}
							onmove={() => {}}
						/>
					</div>
					<div class="casebody">
						<div class="casetop">
							<span class="badge rejected">{c.universeName}</span>
							<span class="mono casemoves">Home <strong>{c.homeSan}</strong> &middot; {c.universeName} <strong>{c.otherSan}</strong></span>
						</div>
						<div class="ct">{c.title}</div>
						<p class="cn">{c.note}</p>
						<div class="caseactions">
							<button class="play" onclick={() => onposition(c.fen, c.universeSlug)}>Try position <span aria-hidden="true">&rarr;</span></button>
							<button class="watch-mini" onclick={() => onplay(c.universeSlug)}>New game</button>
						</div>
					</div>
				</article>
			{/each}
		</div>
	</section>

	<!-- 6. "What if?" rabbit holes + Open source plate -->
	<section class="sec holes-sec" id="holes" use:reveal>
		<header class="head">
			<h2>Open questions &amp; weird laws to test next.</h2>
			<p class="lede">Any new law has to be written from field quantities alone and beat Home in the Ledger.</p>
		</header>
		<div class="holesgrid">
			{#each RABBIT_HOLES as h (h.title)}
				<div class="hole">
					<div class="htitle">{h.title}</div>
					<p class="hnote">{h.note}</p>
				</div>
			{/each}
		</div>
	</section>

	<section class="open" use:reveal aria-labelledby="open-h">
		<div class="plate">
			<div class="opentext">
				<svg width="32" height="32" viewBox="0 0 20 20" aria-hidden="true"
					><circle cx="10" cy="10" r="4" fill="currentColor" /><ellipse cx="10" cy="10" rx="9" ry="3.4" fill="none" stroke="currentColor" stroke-width="1.2" transform="rotate(-20 10 10)" /></svg
				>
				<h2 id="open-h">Open source, all of it.</h2>
				<p>The equations, every match result, and every number on this page live on GitHub.</p>
				<a class="problems" href="https://github.com/r-baruah/kepler-64/blob/main/docs/v1/11_OPEN_PROBLEMS.md">Read the open problems <span aria-hidden="true">&rarr;</span></a>
				<div class="openbtns">
					<a class="b1" href="https://github.com/r-baruah/kepler-64"><StarIcon size={17} /><span>Star on GitHub</span></a>
					<a class="b2" href="https://github.com/r-baruah/kepler-64">View the code</a>
					<button class="b2" onclick={() => (citeOpen = true)}>Cite</button>
				</div>
			</div>
			<div class="photo">
				<div class="duo">
					<picture>
						<source type="image/webp" srcset="/images/earthrise-as17-152-23272-800.webp 800w, /images/earthrise-as17-152-23272.webp 1280w" sizes="(min-width: 700px) 60vw, 130vw" />
						<img
							src="/images/earthrise-as17-152-23272.jpg"
							alt="A crescent Earth rising over the grey, cratered horizon of the Moon, seen from Apollo 17 in lunar orbit."
							width="1280"
							height="1280"
							loading="lazy"
							decoding="async"
						/>
					</picture>
				</div>
			</div>
		</div>
		<p class="platecap mono">Earth rising over the Moon, Apollo 17, 1972&nbsp;&middot;&nbsp;NASA</p>
	</section>

	<footer class="foot">
		<span>Made by <a href="https://ripuranjan.com">Ripuranjan Baruah</a></span>
		<a href="https://github.com/r-baruah/kepler-64">GitHub</a>
	</footer>
</div>

{#if citeOpen}
	<Sheet title="Cite Kepler-64" onclose={() => (citeOpen = false)}>
		<pre class="bib mono">{facts.cite.bibtex}</pre>
		<button class="copy" onclick={copyCite} aria-live="polite">{copied ? 'Copied' : 'Copy BibTeX'}</button>
	</Sheet>
{/if}

<style>
	.landing {
		max-width: 1280px;
		margin: 0 auto;
		padding: 0 var(--gutter);
	}
	.sec {
		scroll-margin-top: 64px;
		padding: 44px 0;
		display: flex;
		flex-direction: column;
		gap: 24px;
		border-top: 1px solid var(--line);
	}
	.head {
		display: flex;
		flex-direction: column;
		gap: 10px;
	}
	h2 {
		margin: 0;
		font-size: clamp(28px, 6.5vw, 34px);
		font-weight: 300;
		letter-spacing: -0.03em;
		line-height: 1.08;
		text-wrap: balance;
		overflow-wrap: anywhere;
	}
	h3 {
		margin: 0;
		font-size: 20px;
		font-weight: 400;
		letter-spacing: -0.02em;
		color: var(--ink);
	}
	p {
		margin: 0;
		font-size: 15.5px;
		line-height: 1.55;
		color: var(--ink-2);
	}
	.lede {
		max-width: 38em;
	}
	.subhead {
		font-size: 11px;
		text-transform: uppercase;
		letter-spacing: 0.04em;
		color: var(--muted);
	}

	/* 1. how it works */
	.pin,
	.pinbox {
		display: contents;
	}
	@media (max-width: 599px) and (prefers-reduced-motion: no-preference) {
		.pin:global(.pinned) {
			display: block;
		}
		.pin:global(.pinned)::after {
			content: '';
			display: block;
			height: var(--pin-dist, 0px);
		}
		.pin:global(.pinned) .pinbox {
			display: flex;
			flex-direction: column;
			gap: 20px;
			position: sticky;
			top: 68px;
		}
	}
	.example {
		margin: 0;
		display: flex;
		flex-direction: column;
		gap: 10px;
		padding: 16px;
		background: var(--card);
		border-radius: var(--radius-card);
		border: 1px solid var(--line);
	}
	.exboard {
		width: min(100%, 260px);
		align-self: center;
	}
	.example figcaption {
		font-size: var(--t-sm);
		color: var(--ink-2);
		line-height: 1.45;
		text-align: center;
	}
	.k {
		display: block;
		font-size: 11px;
		color: var(--accent);
		text-transform: uppercase;
		letter-spacing: 0.04em;
		margin-bottom: 2px;
	}
	.namenote {
		font-size: var(--t-sm);
		color: var(--muted);
		max-width: 44em;
	}

	/* 2. findings: clean unboxed hairline list, separate field notes, 2-col evidence */
	.map {
		list-style: none;
		margin: 0;
		padding: 0;
		border-top: 1px solid var(--line);
		border-bottom: 1px solid var(--line);
	}
	.map li {
		display: grid;
		grid-template-columns: 56px minmax(0, 1fr);
		grid-template-areas: 'fig idea' 'fig phys';
		column-gap: 14px;
		row-gap: 2px;
		align-items: center;
		padding: 14px 0;
		border-top: 1px solid var(--line);
	}
	.map li:first-child {
		border-top: none;
	}
	.idea {
		grid-area: idea;
		font-size: var(--t-md);
		font-weight: 500;
		color: var(--ink);
	}
	.phys {
		grid-area: phys;
		font-size: var(--t-sm);
		line-height: 1.5;
		color: var(--muted);
	}
	.phys a {
		color: var(--accent);
	}
	.phys .mono {
		white-space: nowrap;
	}
	.fig {
		grid-area: fig;
		justify-self: start;
	}
	.map .open-row .idea,
	.map .open-row .phys {
		color: var(--faint);
	}
	.fig .g {
		fill: none;
		stroke: var(--orn);
		stroke-width: 1;
	}
	.fig .o {
		fill: var(--pull-w);
		opacity: 0.45;
	}
	.fig .w {
		fill: var(--pull-w);
		opacity: 0.35;
	}
	.fig .k {
		fill: var(--pull-b);
		opacity: 0.22;
	}
	.fig .r {
		stroke: var(--accent);
		stroke-width: 1.4;
		fill: none;
	}
	.fig .r.dim {
		stroke: var(--orn);
		stroke-dasharray: 1.5 1.5;
	}
	.fig .e {
		stroke: var(--pull-w-line);
		stroke-width: 1.4;
		fill: none;
	}
	.fig .b {
		fill: var(--ink);
	}
	.fig .blk {
		fill: var(--card);
		stroke: var(--ink);
		stroke-width: 1.2;
	}
	.fig .qm {
		font-size: 11px;
		fill: var(--faint);
	}
	.bars .lb {
		fill: var(--accent);
	}
	.bars .tb {
		fill: var(--orn);
	}

	.obs {
		display: flex;
		flex-direction: column;
		gap: 12px;
	}
	.obsgrid {
		display: grid;
		grid-template-columns: 1fr;
		gap: 12px;
	}
	.ocard {
		background: var(--card);
		border: 1px solid var(--line);
		border-radius: var(--radius-card-sm);
		padding: 16px;
		display: flex;
		flex-direction: column;
		gap: 6px;
	}
	.onum {
		font-size: 26px;
		font-weight: 400;
		letter-spacing: -0.03em;
		color: var(--ink);
		font-variant-numeric: tabular-nums;
	}
	.onum span {
		font-size: 13px;
		font-weight: 400;
		color: var(--muted);
		margin-left: 4px;
	}
	.otitle {
		font-size: var(--t-md);
		font-weight: 500;
		color: var(--ink);
	}
	.ocard p {
		font-size: var(--t-sm);
		line-height: 1.5;
		color: var(--muted);
	}

	.evidence-pair {
		display: grid;
		grid-template-columns: 1fr;
		gap: 16px;
	}
	.evcard {
		background: var(--card);
		border: 1px solid var(--line);
		border-radius: var(--radius-card);
		padding: 20px;
		display: flex;
		flex-direction: column;
		gap: 12px;
		min-width: 0;
	}
	.proof-top {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: 6px 16px;
	}
	.big {
		font-size: 52px;
		font-weight: 300;
		letter-spacing: -0.04em;
		line-height: 1;
		color: var(--ink);
		font-variant-numeric: tabular-nums;
	}
	.big span {
		font-size: 0.48em;
		margin-left: 2px;
		color: var(--ink-2);
	}
	.proofline {
		font-size: var(--t-md);
		color: var(--ink);
	}
	.wdl {
		display: flex;
		gap: 2px;
		height: 6px;
	}
	.wdl span {
		flex-basis: 0;
		border-radius: 2px;
		min-width: 3px;
	}
	.wdl .w {
		background: var(--accent);
	}
	.wdl .d {
		background: var(--orn);
	}
	.wdl .l {
		background: var(--ink);
		opacity: 0.8;
	}
	.wdlkeys {
		display: flex;
		justify-content: space-between;
		font-size: 11px;
		color: var(--muted);
	}
	.fine {
		font-size: var(--t-sm);
		line-height: 1.5;
		color: var(--muted);
	}
	.try {
		align-self: flex-start;
		margin-top: auto;
		min-height: 44px;
		padding: 0 20px;
		border-radius: var(--radius-pill);
		border: 1px solid var(--ink);
		background: var(--ink);
		color: var(--on-ink);
		font-size: 14.5px;
		font-weight: 500;
		white-space: nowrap;
	}
	.try:hover {
		background: var(--ink-2);
	}

	.curvesvg {
		width: 100%;
		height: auto;
		display: block;
		margin-top: auto;
	}
	.caxis {
		stroke: var(--line-strong);
		stroke-width: 1;
	}
	.cline {
		fill: none;
		stroke: var(--accent);
		stroke-width: 2;
		stroke-linejoin: round;
	}
	.cpt {
		fill: var(--card);
		stroke: var(--accent);
		stroke-width: 2;
	}
	.cpt.home {
		fill: var(--accent);
	}
	.clbl {
		font-family: var(--font-mono);
		font-size: 10px;
		fill: var(--muted);
	}
	.cval {
		font-family: var(--font-mono);
		font-size: 11px;
		fill: var(--ink-2);
	}
	.cval.home {
		fill: var(--accent);
		font-weight: 600;
	}

	/* 3. Multiverse Round-Robin responsive table (Modern Web Guidance container-responsive pattern) */
	.table-wrap {
		background: var(--card);
		border: 1px solid var(--line);
		border-radius: var(--radius-card);
		overflow-x: auto;
		container-type: inline-size;
	}
	.rr {
		width: 100%;
		border-collapse: separate;
		border-spacing: 0;
		font-size: 14px;
	}
	.rr thead th {
		position: sticky;
		top: 0;
		z-index: 1;
		background: var(--bg-2);
		text-align: left;
		padding: 11px 14px;
		font-family: var(--font-mono);
		font-size: 11px;
		font-weight: 500;
		text-transform: uppercase;
		letter-spacing: 0.04em;
		color: var(--muted);
		border-bottom: 1px solid var(--line);
		white-space: nowrap;
	}
	.rr tbody th,
	.rr tbody td {
		padding: 11px 14px;
		border-bottom: 1px solid var(--line);
		vertical-align: middle;
	}
	.rr tbody tr:last-child th,
	.rr tbody tr:last-child td {
		border-bottom: none;
	}
	.rr tbody tr.is-home {
		background: color-mix(in srgb, var(--accent) 6%, var(--card));
	}
	.rk {
		width: 38px;
		color: var(--muted);
	}
	.uname-cell {
		text-align: left;
		font-weight: 500;
		color: var(--ink);
		white-space: nowrap;
	}
	.score-cell {
		min-width: 140px;
	}
	.sc-num {
		display: inline-block;
		width: 48px;
		font-weight: 500;
		color: var(--ink);
	}
	.sc-bar {
		display: inline-block;
		vertical-align: middle;
		width: 78px;
		height: 5px;
		border-radius: 3px;
		background: var(--soft);
		overflow: hidden;
	}
	.sc-bar span {
		display: block;
		height: 100%;
		background: var(--accent);
	}
	.wdl-cell,
	.vh-cell {
		white-space: nowrap;
		font-size: 13px;
		color: var(--ink-2);
	}
	.muted {
		color: var(--muted);
	}
	.rr thead th.act-col {
		text-align: right;
	}
	.act-cell {
		text-align: right;
		white-space: nowrap;
	}
	.tbtn {
		min-height: 32px;
		padding: 0 11px;
		border-radius: var(--radius-pill);
		border: 1px solid var(--line-strong);
		background: var(--bg);
		color: var(--ink);
		font-size: 12.5px;
		font-weight: 500;
		margin-left: 6px;
		white-space: nowrap;
	}
	.tbtn:hover {
		border-color: var(--ink);
	}
	.tbtn.watch {
		min-width: 120px;
		text-align: center;
		background: none;
		border-color: transparent;
		color: var(--accent);
	}
	.tbtn.watch:hover {
		background: var(--accent-soft);
		border-color: transparent;
	}
	@container (width < 640px) {
		.rr thead {
			display: none;
		}
		.rr,
		.rr tbody,
		.rr tr,
		.rr th,
		.rr td {
			display: block;
		}
		.rr tbody tr {
			padding: 12px 14px;
			border-bottom: 1px solid var(--line);
			display: grid;
			grid-template-columns: auto 1fr;
			gap: 4px 10px;
			align-items: center;
		}
		.rr tbody tr:last-child {
			border-bottom: none;
		}
		.rr tbody th,
		.rr tbody td {
			padding: 2px 0;
			border-bottom: none;
		}
		.rk {
			width: auto;
			font-size: 12px;
		}
		.uname-cell {
			font-size: 15px;
		}
		.score-cell,
		.wdl-cell,
		.vh-cell,
		.act-cell {
			grid-column: 1 / -1;
			text-align: left;
		}
		.wdl-cell::before,
		.vh-cell::before {
			content: attr(data-label) ': ';
			color: var(--muted);
			font-family: var(--font-sans);
		}
		.act-cell {
			margin-top: 6px;
			display: flex;
			gap: 8px;
		}
		.tbtn {
			margin-left: 0;
		}
	}

	/* Empty-board check */
	.endgame-block {
		display: flex;
		flex-direction: column;
		gap: 16px;
		padding-top: 16px;
	}
	.endgame-head {
		display: flex;
		flex-direction: column;
		gap: 6px;
		max-width: 48em;
	}
	.eggrid {
		display: grid;
		grid-template-columns: 1fr;
		gap: 12px;
	}
	.egcard {
		background: var(--card);
		border: 1px solid var(--line);
		border-radius: var(--radius-card-sm);
		padding: 16px;
		display: flex;
		flex-direction: column;
		gap: 8px;
	}
	.egtop {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 8px;
	}
	.egmoves {
		font-size: 12px;
		color: var(--muted);
	}
	.egname {
		font-size: var(--t-md);
		font-weight: 500;
		color: var(--ink);
	}
	.egnote {
		font-size: var(--t-sm);
		line-height: 1.48;
		color: var(--muted);
	}
	.smplay {
		margin-top: auto;
		align-self: flex-start;
		min-height: 36px;
		font-size: 13.5px;
	}

	/* 4. Ledger & Alternate Universes (FIXED grids!) */
	.keptrow {
		display: grid;
		grid-template-columns: 1fr;
		gap: 12px;
	}
	.kcard {
		background: var(--card);
		border: 1px solid var(--line);
		border-radius: var(--radius-card-sm);
		padding: 16px 18px;
		display: flex;
		flex-direction: column;
		gap: 6px;
	}
	.ct {
		font-size: var(--t-lg);
		font-weight: 500;
		color: var(--ink);
		line-height: 1.3;
	}
	.cn {
		font-size: var(--t-sm);
		line-height: 1.5;
		color: var(--muted);
	}
	.badge {
		align-self: flex-start;
		font-family: var(--font-mono);
		font-size: 10.5px;
		font-weight: 500;
		text-transform: uppercase;
		letter-spacing: 0.04em;
		border-radius: var(--radius-pill);
		padding: 3px 9px;
		color: var(--on-ink);
		background: var(--ink);
	}
	.badge.back {
		background: var(--accent);
		color: var(--on-accent);
	}
	.badge.rejected,
	.badge.rejected-twice {
		background: none;
		color: var(--muted);
		border: 1px dashed var(--faint);
		padding: 2px 8px;
	}
	.uni-group {
		display: flex;
		flex-direction: column;
		gap: 12px;
	}
	.ughead {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 8px 12px;
	}
	.unigrid {
		display: grid;
		grid-template-columns: 1fr;
		gap: 14px;
	}
	.uni {
		display: flex;
		flex-direction: column;
		gap: 10px;
		padding: 14px 14px 10px;
		border-radius: var(--radius-card-sm);
		background: var(--card);
		border: 1px solid var(--line);
		min-width: 0;
	}
	.unibody {
		display: flex;
		flex-direction: column;
		gap: 2px;
	}
	.uname {
		font-size: var(--t-md);
		font-weight: 500;
		color: var(--ink);
	}
	.utag {
		font-size: 12.5px;
		line-height: 1.4;
		color: var(--muted);
	}
	.unifoot {
		margin-top: auto;
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 8px;
		padding-top: 6px;
		border-top: 1px solid var(--line);
	}
	.play {
		min-height: 36px;
		padding: 0 2px;
		border: none;
		background: none;
		color: var(--accent);
		font-size: 14px;
		font-weight: 500;
		white-space: nowrap;
	}
	.play:hover {
		text-decoration: underline;
	}
	.watch-mini {
		min-height: 32px;
		padding: 0 10px;
		border-radius: var(--radius-pill);
		border: 1px solid var(--line-strong);
		background: none;
		color: var(--ink-2);
		font-size: 12.5px;
		font-weight: 500;
		white-space: nowrap;
	}
	.watch-mini:hover {
		border-color: var(--ink);
		color: var(--ink);
	}

	/* 5. Broken laws on a real board */
	.casesgrid {
		display: grid;
		grid-template-columns: 1fr;
		gap: 16px;
	}
	.casecard {
		background: var(--card);
		border: 1px solid var(--line);
		border-radius: var(--radius-card);
		padding: 18px;
		display: flex;
		flex-direction: column;
		gap: 14px;
	}
	.caseboard {
		width: min(100%, 248px);
		align-self: center;
	}
	.casebody {
		display: flex;
		flex-direction: column;
		gap: 8px;
		align-items: flex-start;
		flex: 1;
	}
	.casetop {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 8px;
	}
	.casemoves {
		font-size: 12px;
		color: var(--muted);
	}
	.casemoves strong {
		color: var(--ink);
		font-weight: 500;
	}
	.caseactions {
		margin-top: auto;
		padding-top: 6px;
		display: flex;
		align-items: center;
		gap: 12px;
	}

	/* 6. "What if?" rabbit holes */
	.holesgrid {
		display: grid;
		grid-template-columns: 1fr;
		gap: 12px;
	}
	.hole {
		padding: 16px;
		border-radius: var(--radius-card-sm);
		background: var(--card);
		border: 1px solid var(--line);
		display: flex;
		flex-direction: column;
		gap: 4px;
	}
	.htitle {
		font-size: var(--t-md);
		font-weight: 500;
		color: var(--ink);
	}
	.hnote {
		font-size: var(--t-sm);
		line-height: 1.5;
		color: var(--muted);
	}

	/* 7. Open source photo plate */
	.open {
		margin: 16px 0;
		display: flex;
		flex-direction: column;
		gap: 12px;
	}
	.plate {
		position: relative;
		overflow: hidden;
		border-radius: 24px;
		background: var(--plate-lo);
		color: var(--band-ink);
		outline: 1px solid var(--line-strong);
		outline-offset: 5px;
		display: flex;
		flex-direction: column;
	}
	.plate::after {
		content: '';
		position: absolute;
		inset: 0;
		z-index: 2;
		border-radius: inherit;
		box-shadow: inset 0 0 0 1px var(--line);
		pointer-events: none;
	}
	.opentext {
		position: relative;
		z-index: 1;
		display: flex;
		flex-direction: column;
		gap: 12px;
		padding: 28px 22px 4px;
	}
	.open h2 {
		font-size: 28px;
		letter-spacing: -0.03em;
	}
	.opentext p {
		color: var(--band-muted);
		font-size: 16px;
		max-width: 460px;
	}
	.problems {
		align-self: flex-start;
		color: var(--band-ink);
		font-size: var(--t-md);
		min-height: var(--tap);
		display: inline-flex;
		align-items: center;
		gap: 6px;
	}
	.problems:hover {
		color: var(--band-ink);
		opacity: 0.8;
	}
	.openbtns {
		display: flex;
		flex-direction: column;
		gap: 10px;
		margin-top: 6px;
	}
	.openbtns a,
	.openbtns button {
		display: flex;
		align-items: center;
		justify-content: center;
		text-decoration: none;
		font-size: 15px;
		border-radius: var(--radius-pill);
		min-height: 48px;
		padding: 0 22px;
		background: none;
		white-space: nowrap;
	}
	.b1 {
		--star: var(--star-lt);
		--star-edge: var(--star-lt-edge);
		gap: 8px;
		background: var(--band-ink) !important;
		color: var(--plate-lo);
		min-height: 52px !important;
	}
	.b1:hover {
		color: var(--plate-lo);
		opacity: 0.9;
	}
	.b2 {
		border: 1px solid color-mix(in srgb, var(--band-ink) 40%, transparent);
		color: var(--band-ink);
	}
	.b2:hover {
		color: var(--band-ink);
		border-color: var(--band-ink);
	}
	.photo {
		position: relative;
		overflow: hidden;
		aspect-ratio: 4 / 3;
		--s: 125%;
		--ex: 46%;
		--ey: 62%;
	}
	.duo {
		position: absolute;
		left: var(--ex);
		top: var(--ey);
		width: var(--s);
		aspect-ratio: 1;
		transform: translate(-47.5%, -58%);
		background: var(--plate-hi);
		isolation: isolate;
	}
	.duo::after {
		content: '';
		position: absolute;
		inset: 0;
		background: var(--plate-lo);
		mix-blend-mode: screen;
		pointer-events: none;
	}
	.duo img {
		display: block;
		width: 100%;
		height: 100%;
		filter: grayscale(1) contrast(1.14);
		mix-blend-mode: multiply;
	}
	.platecap {
		margin: 4px 0 0;
		padding: 0 6px;
		font-size: 11.5px;
		line-height: 1.5;
		color: var(--muted);
	}
	.foot {
		padding: 16px 0 32px;
		font-size: 13px;
		color: var(--muted);
		line-height: 1.7;
		display: flex;
		flex-direction: column;
		gap: 2px;
	}
	.foot a {
		color: var(--muted);
	}
	.foot a:hover {
		color: var(--accent);
	}
	.bib {
		margin: 0;
		padding: 14px;
		border-radius: var(--radius-card-sm);
		background: var(--bg-2);
		border: 1px solid var(--line);
		font-size: 12px;
		line-height: 1.6;
		white-space: pre-wrap;
		word-break: break-word;
		color: var(--ink);
	}
	.copy {
		min-height: 48px;
		border-radius: var(--radius-pill);
		border: 1px solid var(--ink);
		background: var(--ink);
		color: var(--on-ink);
		font-size: 15px;
		font-weight: 500;
	}

	@media (max-width: 699px) {
		.opentext {
			gap: 0;
			padding: 28px 20px 16px;
		}
		.opentext > svg {
			margin-bottom: 14px;
		}
		.open h2 {
			font-size: clamp(27px, 7.6vw, 31px);
		}
		.opentext p {
			margin-top: 10px;
			max-width: 30ch;
			text-wrap: pretty;
		}
		.problems {
			margin-top: 4px;
		}
		.openbtns {
			display: grid;
			grid-template-columns: 1fr 1fr;
			gap: 10px;
			margin-top: 12px;
		}
		.openbtns .b1 {
			grid-column: 1 / -1;
		}
		.openbtns a,
		.openbtns button {
			padding: 0 12px;
		}
		.photo {
			aspect-ratio: 5 / 3;
			--s: 132%;
			--ex: 60%;
			--ey: 56%;
		}
	}

	@media (min-width: 640px) {
		.obsgrid,
		.unigrid,
		.eggrid,
		.holesgrid {
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}
		.keptrow {
			grid-template-columns: repeat(3, minmax(0, 1fr));
		}
	}

	@media (min-width: 700px) {
		.plate {
			display: grid;
			grid-template-columns: minmax(0, 5fr) minmax(0, 6fr);
		}
		.opentext {
			padding: 36px 28px 36px 32px;
		}
		.photo {
			aspect-ratio: auto;
			container-type: size;
			--s: max(110cqw, 130cqh);
			--ex: 45%;
			--ey: 60%;
		}
	}

	@media (min-width: 960px) {
		.landing {
			padding: 0 48px;
		}
		.sec {
			padding: 76px 0;
			gap: 32px;
		}
		.head {
			display: grid;
			grid-template-columns: minmax(0, 1fr) minmax(0, 460px);
			column-gap: 56px;
			align-items: end;
		}
		h2 {
			font-size: 44px;
			letter-spacing: -0.035em;
			line-height: 1.06;
		}
		.lede {
			font-size: 17px;
			line-height: 1.55;
		}
		#how {
			display: grid;
			grid-template-columns: minmax(0, 1fr) 340px;
			column-gap: 20px;
			align-items: stretch;
		}
		#how .head,
		.namenote {
			grid-column: 1 / -1;
		}
		.exboard {
			width: min(100%, 280px);
		}
		.example {
			padding: 22px;
			justify-content: center;
		}
		.map li {
			grid-template-columns: minmax(0, 0.72fr) 68px minmax(0, 1.5fr);
			grid-template-areas: 'idea fig phys';
			column-gap: 24px;
		}
		.obsgrid {
			grid-template-columns: repeat(4, minmax(0, 1fr));
			gap: 14px;
		}
		.evidence-pair {
			grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr);
			gap: 18px;
		}
		.big {
			font-size: 64px;
		}
		.eggrid {
			grid-template-columns: repeat(5, minmax(0, 1fr));
			gap: 12px;
		}
		.unigrid.cols-3 {
			grid-template-columns: repeat(3, minmax(0, 1fr));
			gap: 16px;
		}
		.unigrid.cols-4 {
			grid-template-columns: repeat(4, minmax(0, 1fr));
			gap: 16px;
		}
		.casesgrid {
			grid-template-columns: repeat(3, minmax(0, 1fr));
			gap: 18px;
		}
		.holesgrid {
			grid-template-columns: repeat(5, minmax(0, 1fr));
			gap: 12px;
		}
		.plate {
			border-radius: 28px;
			grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
		}
		.opentext {
			padding: 56px 24px 56px 56px;
		}
		.open h2 {
			font-size: 40px;
			letter-spacing: -0.035em;
		}
		.opentext p {
			font-size: 17px;
			line-height: 1.55;
		}
		.openbtns {
			flex-direction: row;
			flex-wrap: wrap;
			margin-top: 14px;
		}
		.openbtns a,
		.openbtns button {
			padding: 0 20px;
		}
		.platecap {
			font-size: 12px;
		}
		.foot {
			flex-direction: row;
			justify-content: space-between;
			align-items: center;
			height: 112px;
			padding: 0;
		}
	}
</style>
