<script lang="ts">
	import { onDestroy } from 'svelte';
	import Board from '$lib/components/Board.svelte';
	import PhysicsPlate from '$lib/components/PhysicsPlate.svelte';
	import Sheet from '$lib/components/Sheet.svelte';
	import StarIcon from '$lib/components/StarIcon.svelte';
	import UniverseSystem from '$lib/components/UniverseSystem.svelte';
	import { parsePlacement, sqIndex } from '$lib/chess';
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
	}
	let { facts, ready, generationUrl, onplay }: Props = $props();

	const landing = $derived(facts.landing);
	const home = $derived(facts.presets[0]);
	const fmt = (n: number) => n.toLocaleString('en-US');

	// ---- 1. the worked example: a rook stops at its own pawn ------------------------------
	// The board shows only the rook and the pawn. The engine needs both kings to accept a position, so
	// they stand far from the rook's lines (a8, h8) and do not change its squares.
	const SHOWN_FEN = '8/8/8/8/3P4/8/3R4/8 w - - 0 1';
	const DEMO_FEN = 'K6k/8/8/8/3P4/8/3R4/8 w - - 0 1';
	// The field example in the plate: a white knight on c3 and a black bishop on f5 (kings in far corners).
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

	// ---- 2. what nobody wrote down -------------------------------------------------------
	const ablation = $derived(landing.ablation);
	const proof = $derived(landing.proof);
	const extMatch = $derived(landing.externalMatch);
	const sigmaCurve = $derived(landing.sigmaCurve);
	const behavior = $derived(landing.behavior);
	const grandmaster = $derived(landing.grandmaster);
	// SVG coordinates for the 12,000-game Gauss's law phase curve (sigma 0..1 -> x, Elo -380..+30 -> y).
	const curvePts = $derived(
		sigmaCurve.points.map((p) => ({
			...p,
			x: 42 + p.sigma * 440,
			y: 20 + ((20 - p.elo) / 390) * 116
		}))
	);
	const curvePath = $derived(curvePts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' '));
	// Piece values from the equal-start control run (the Genesis universe), as multiples of the knight.
	const genesis = $derived(facts.presets.find((p) => p.slug === 'equal-start'));
	const learned = $derived(genesis ? [1, genesis.constants.m_b / genesis.constants.m_n, genesis.constants.m_r / genesis.constants.m_n, genesis.constants.m_q / genesis.constants.m_n] : null);
	const TRADITIONAL = [1, 1, 5 / 3, 3];
	const ratio = (xs: number[]) => xs.map((x) => x.toFixed(2).replace(/\.?0+$/, '')).join(' : ');
	const BAR_MAX = 3.2;

	// ---- 3. the ledger & broken universes --------------------------------------------
	const BADGE: Record<LedgerCard['verdict'], string> = { kept: 'Kept', back: 'Came back', rejected: 'Rejected', 'rejected-twice': 'Rejected twice' };
	const kept = $derived(landing.ledger.filter((c) => c.universes.length === 0));
	const cut = $derived(landing.ledger.filter((c) => c.universes.length > 0));
	const presetBy = $derived(Object.fromEntries(facts.presets.map((p) => [p.slug, p])));
	const BROKEN_SLUGS = ['antigravity', 'equal-mass', 'vacuum', 'short-light'] as const;
	const brokenUniverses = $derived(BROKEN_SLUGS.map((s) => presetBy[s]).filter(Boolean));
	const cases = $derived(
		landing.cases.map((c) => ({
			...c,
			placement: parsePlacement(c.fen),
			lastMove: { from: sqIndex(c.otherMove.slice(0, 2)), to: sqIndex(c.otherMove.slice(2, 4)) }
		}))
	);

	// ---- 4. cite ---------------------------------------------------------------------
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
	<section class="sec" id="how" use:reveal>
		<!-- Phones: the heading and the cards stick under the header while the cards scroll sideways
		     (src/lib/pinscroll.ts). Elsewhere .pin and .pinbox are display: contents. -->
		<div class="pin" use:pinScroll>
			<div class="pinbox" data-pin-box>
				<header class="head">
					<div class="eyebrow mono"><span class="dot"></span>01 &middot; How it works</div>
					<h2>Real astrophysics failed. So we rebuilt physics for a chessboard.</h2>
					<p class="lede">Version 0 used straight-line Newtonian gravity, tidal forces, a Roche limit, and gravitational waves. An audit showed those space terms changed the chosen move in <strong>0 of 120 positions</strong>. So v1 swapped Euclidean space for move-space: pull travels only along legal lines, stops at the first piece in the way, and never arrives past two moves.</p>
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
		<p class="namenote">Named after Johannes Kepler, who found the planets' laws in observations. Kepler-64 measures its ten constants in its own games.</p>
	</section>

	<section class="sec" id="inside" use:reveal>
		<header class="head">
			<div class="eyebrow mono"><span class="dot"></span>02 &middot; What it found</div>
			<h2>What the universe discovered on its own.</h2>
			<p class="lede">Nobody wrote in piece-square tables, castling rules, opening books, or king safety. Instead of guessing constants by hand, we let the universe play itself until its ten numbers settled — then checked what kind of chess came out.</p>
		</header>
		<div class="inside">
			<ul class="map">
				<li>
					<span class="idea">Mobility</span>
					<svg class="fig" width="40" height="40" viewBox="0 0 28 28" aria-hidden="true"
						><rect x="2" y="2" width="24" height="24" rx="2" class="g" /><path d="M2 10h24M2 18h24M10 2v24M18 2v24" class="g" /><rect x="10" y="10" width="8" height="8" class="o" /><path d="M14 14h12M14 14V2M14 14H2M14 14v12" class="r" /></svg
					>
					<span class="phys">A piece with open lines reaches more squares, so it pulls on more of the board.</span>
				</li>
				<li>
					<span class="idea">Control of space and the centre</span>
					<svg class="fig" width="40" height="40" viewBox="0 0 28 28" aria-hidden="true"
						><rect x="2" y="15" width="24" height="11" class="w" /><rect x="2" y="2" width="24" height="13" class="k" /><rect x="2" y="2" width="24" height="24" rx="2" class="g" /><path d="M2 10h24M2 18h24M10 2v24M18 2v24" class="g" /></svg
					>
					<span class="phys">Held space: each square belongs softly to whichever side pulls harder on it. Pure physics ranks <span class="mono">e3, e4, d4</span> at the top on move 1 and <span class="mono">a3, h3, Na3</span> dead last.</span>
				</li>
				<li>
					<span class="idea">Defended and hanging pieces</span>
					<svg class="fig" width="40" height="40" viewBox="0 0 28 28" aria-hidden="true"
						><circle cx="14" cy="14" r="4" class="b" /><path d="M2 14h6M5 11l3 3-3 3" class="r" /><path d="M26 6l-7 5M22 12l-3-1 1-3M26 22l-7-5M22 16l-3 1 1 3" class="e" /></svg
					>
					<span class="phys">Binding energy: a piece with more enemy pull on it than friendly support is exposed.</span>
				</li>
				<li>
					<span class="idea">Bad bishops, closed positions</span>
					<svg class="fig" width="40" height="40" viewBox="0 0 28 28" aria-hidden="true"
						><rect x="2" y="2" width="24" height="24" rx="2" class="g" /><path d="M6 22l6-6" class="r" /><path d="M12 16l10-10" class="r dim" /><circle cx="6" cy="22" r="2.6" class="b" /><rect x="11" y="12" width="5" height="5" rx="1" class="blk" /></svg
					>
					<span class="phys">Pull stops at the first piece in its way, so a piece boxed in by its own pawns pulls on very little.</span>
				</li>
				<li>
					<span class="idea">Piece values</span>
					{#if learned}
						<svg class="fig bars" width="64" height="40" viewBox="0 0 64 40" role="img" aria-label="Learned ratios {ratio(learned)} beside the traditional {ratio(TRADITIONAL)}">
							{#each learned as r, i (i)}<rect x={i * 7} y={38 - (r / BAR_MAX) * 36} width="5" height={(r / BAR_MAX) * 36} class="lb" />{/each}
							{#each TRADITIONAL as r, i (i)}<rect x={34 + i * 7} y={38 - (r / BAR_MAX) * 36} width="5" height={(r / BAR_MAX) * 36} class="tb" />{/each}
						</svg>
						<span class="phys"
							>Masses were measured by self-play. Started all equal, they sorted themselves to <span class="mono">{ratio(learned)}</span> (knight = 1); the traditional values are
							<span class="mono">{ratio(TRADITIONAL)}</span>. A second run with another seed landed in the same place.</span
						>
					{/if}
				</li>
				<li class="open">
					<span class="idea">King safety</span>
					<svg class="fig" width="40" height="40" viewBox="0 0 28 28" aria-hidden="true"><circle cx="14" cy="14" r="9" class="g" stroke-dasharray="2 2" /><text x="14" y="18" text-anchor="middle" class="qm">?</text></svg>
					<span class="phys"
						>Still open. Two king laws were tried and the Ledger cut both. <a href="https://github.com/r-baruah/kepler-64/blob/main/docs/v1/11_OPEN_PROBLEMS.md">Open problem 1</a></span
					>
				</li>
			</ul>

			<div class="obs">
				<div class="obshead mono">Observed across {behavior.gamesPerUniverse} self-play games per universe from move 1 (depth {behavior.depth}, no opening book)</div>
				<div class="obsgrid">
					<div class="ocard">
						<div class="onum">{behavior.home.castlingPct}% <span>vs {behavior.material.castlingPct}%</span></div>
						<div class="otitle">It castles without a king-safety rule</div>
						<p>Home castles 55&times; more often than material alone — and prefers queenside castling (63 vs 46) because it swings the rook onto the central d-file.</p>
					</div>
					<div class="ocard">
						<div class="onum">{behavior.home.earlyQueenPct}% <span>vs {behavior.material.earlyQueenPct}%</span></div>
						<div class="otitle">An alien habit: early queen sorties</div>
						<p>Nearly three in four sides move the queen within five moves. A heavy queen floods the board with pull, and nobody told Kepler not to bring it out early.</p>
					</div>
					<div class="ocard">
						<div class="onum">{behavior.antigravity.drawPct}% <span>draws</span></div>
						<div class="otitle">Flip held space, and it turns pacifist</div>
						<p>Anti-Gravity avoids the center ({behavior.antigravity.centerPieces} pieces at move 10), hides its queen ({behavior.antigravity.earlyQueenPct}% early), and draws over half its games.</p>
					</div>
					<div class="ocard">
						<div class="onum">{grandmaster.operaMatches}/{grandmaster.operaPlies} <span>({grandmaster.operaMatchPct}%)</span></div>
						<div class="otitle">Matching Paul Morphy's Opera Game</div>
						<p>At depth 4, physics matched every move of Morphy's closing attack from <span class="mono">11.Bxb5+</span> through <span class="mono">13.Rxd7</span> and <span class="mono">16.Qb8+</span> to checkmate.</p>
					</div>
				</div>
			</div>

			<div class="curve">
				<div class="curvetext">
					<div class="obshead mono">Gauss's law on a chessboard &middot; {fmt(sigmaCurve.totalGames)} deterministic games (depth {sigmaCurve.depth})</div>
					<div class="ct">Too little spreading breaks the board. Exact conservation dilutes it too much.</div>
					<p class="cn">Sweeping flux spreading <span class="mono">&sigma;</span> from <span class="mono">0</span> (every reached square gets full pull: <strong>&minus;343 Elo</strong>) to <span class="mono">1</span> (exact flux conservation: <strong>&minus;125 Elo</strong>) produces a smooth curve peaking right where self-play settled (<span class="mono">&sigma; = {sigmaCurve.baselineSigma.toFixed(2)}</span>).</p>
				</div>
				<svg class="curvesvg" viewBox="0 0 510 162" role="img" aria-label="Playing strength vs flux spreading sigma from 0 (-343 Elo) peaking at Home 0.58 (0 Elo) down to 1.0 (-125 Elo)">
					<line class="caxis" x1="42" y1="26" x2="482" y2="26" stroke-dasharray="3 3" />
					<line class="caxis" x1="42" y1="136" x2="482" y2="136" />
					<text class="clbl" x="36" y="30" text-anchor="end">0</text>
					<text class="clbl" x="36" y="85" text-anchor="end">&minus;200</text>
					<text class="clbl" x="36" y="138" text-anchor="end">&minus;360</text>
					<path class="cline" d={curvePath} />
					{#each curvePts as pt (pt.sigma)}
						<circle class="cpt" class:home={pt.baseline} cx={pt.x} cy={pt.y} r={pt.baseline ? 5 : 3.5} />
						<text class="clbl" x={pt.x} y="152" text-anchor="middle">{pt.baseline ? pt.sigma.toFixed(2) : pt.sigma.toFixed(1)}</text>
						{#if pt.baseline}
							<text class="cval home" x={pt.x} y={pt.y - 10} text-anchor="middle">Home</text>
						{:else if pt.sigma === 0 || pt.sigma === 1}
							<text class="cval" x={pt.x + (pt.sigma === 0 ? 12 : -4)} y={pt.y - 8} text-anchor={pt.sigma === 0 ? 'start' : 'end'}>{Math.round(pt.elo)}</text>
						{/if}
					{/each}
				</svg>
			</div>

			<div class="proof">
				<div class="big">+{ablation.elo}<span>Elo</span></div>
				<div class="prooftext">
					<p class="proofline">
						With the exact same search (depth {ablation.depth}), the physics beats plain material counting by <strong>+{ablation.elo} Elo</strong> [{ablation.lo95}, +{ablation.hi95}] — scoring {ablation.scorePercent}% over {fmt(ablation.games)} games.
					</p>
					<div class="wdl" role="img" aria-label="{ablation.w} wins, {ablation.d} draws, {ablation.l} losses">
						<span class="w" style:flex-grow={ablation.w}></span><span class="d" style:flex-grow={ablation.d}></span><span class="l" style:flex-grow={ablation.l}></span>
					</div>
					<div class="wdlkeys mono" aria-hidden="true"><span>{fmt(ablation.w)} won</span><span>{fmt(ablation.d)} drawn</span><span>{fmt(ablation.l)} lost</span></div>
				</div>
				<p class="fine">
					External reference (no handicapping): Gen 4 scored <strong>{extMatch.scorePercent}%</strong> ({extMatch.w}W / {extMatch.d}D / {extMatch.l}L, <strong>+{extMatch.eloDiff} Elo</strong> [+{extMatch.lo95}, +{extMatch.hi95}]) against full-strength {extMatch.shortName} (tapered piece-square tables, {extMatch.tc}s, {extMatch.games} games). On the {proof.opponent} ladder, Gen {proof.generation} scored {proof.scorePercent}% ({proof.w}W / {proof.d}D / {proof.l}L) at <span class="mono">UCI_Elo</span> {proof.setting}.
				</p>
			</div>
			<button class="try" onclick={() => onplay(home.slug)}>Try beating it <span aria-hidden="true">&rarr;</span></button>
		</div>
	</section>

	<section class="sec" id="ledger" use:reveal>
		<header class="head">
			<div class="eyebrow mono"><span class="dot"></span>03 &middot; The Law Ledger</div>
			<h2>Every law has to earn its place.</h2>
			<p class="lede">Each law played thousands of games against a copy of the engine without it. Laws that helped stayed. The rest are kept as alternate universes: Home with one law switched back on, playable below.</p>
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
		<div class="cutrow">
			{#each cut as c (c.id)}
				<div class="ucard" class:wide={c.universes.length > 1}>
					<div class="uhead">
						<span class="badge {c.verdict}">{BADGE[c.verdict]}</span>
						<div class="ct">{c.title}</div>
						<div class="cn">{c.note}</div>
					</div>
					<div class="unis">
						{#each c.universes as slug (slug)}
							{@const p = presetBy[slug]}
							<div class="uni">
								<UniverseSystem constants={p.constants} slug={p.slug} name={p.name} />
								<div class="unifoot">
									<span class="uname">{p.name}</span>
									<button class="play" onclick={() => onplay(p.slug)}>Play {p.name} <span aria-hidden="true">&rarr;</span></button>
								</div>
							</div>
						{/each}
					</div>
				</div>
			{/each}
		</div>

		{#if brokenUniverses.length}
			<div class="ucard brokenblock">
				<div class="uhead">
					<span class="badge rejected">Broken laws</span>
					<div class="ct">What if you break one of the surviving laws?</div>
					<div class="cn">Home's constants with one physical rule flipped, equalised, or cut off. Untrained variants — play them to feel what each law was doing.</div>
				</div>
				<div class="unis brokengrid">
					{#each brokenUniverses as p (p.slug)}
						<div class="uni">
							<UniverseSystem constants={p.constants} slug={p.slug} name={p.name} />
							<div class="unifoot">
								<span class="uname">{p.name}</span>
								<button class="play" onclick={() => onplay(p.slug)}>Play {p.name} <span aria-hidden="true">&rarr;</span></button>
							</div>
						</div>
					{/each}
				</div>
			</div>
		{/if}
	</section>

	<section class="sec" id="cases" use:reveal>
		<header class="head">
			<div class="eyebrow mono"><span class="dot"></span>04 &middot; Broken laws in play</div>
			<h2>How the rejected laws break on a real board.</h2>
			<p class="lede">Numbers like −103 Elo don't tell you what a bad physical law actually looks like at the board. Here are three real positions where Home and a broken universe disagree.</p>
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
							<span class="mono casemoves">Home <strong>{c.homeMove}</strong> &middot; {c.universeName} <strong>{c.otherMove}</strong></span>
						</div>
						<div class="ct">{c.title}</div>
						<p class="cn">{c.note}</p>
						<button class="play" onclick={() => onplay(c.universeSlug)}>Play {c.universeName} <span aria-hidden="true">&rarr;</span></button>
					</div>
				</article>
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
				<p>The equations, every test run, and every number on this page are on GitHub.</p>
				<a class="problems" href="https://github.com/r-baruah/kepler-64/blob/main/docs/v1/11_OPEN_PROBLEMS.md">Open problems <span aria-hidden="true">&rarr;</span></a>
				<div class="openbtns">
					<a class="b1" href="https://github.com/r-baruah/kepler-64"><StarIcon size={17} /><span>Star on GitHub</span></a>
					<a class="b2" href="https://github.com/r-baruah/kepler-64">View the code</a>
					<button class="b2" onclick={() => (citeOpen = true)}>Cite</button>
				</div>
			</div>
			<!-- The photograph, in the plate's two tones (see .duo). Its sky is the plate's own colour, so the
			     photo has no visible edge on the sky side; the text never sits over the Moon or the Earth. -->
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
		padding: 40px 0;
		display: flex;
		flex-direction: column;
		gap: 20px;
		border-top: 1px solid var(--line);
	}
	.head {
		display: flex;
		flex-direction: column;
		gap: 12px;
	}
	.eyebrow {
		display: flex;
		align-items: center;
		gap: 8px;
		font-size: var(--t-xs);
		font-weight: 500;
		color: var(--accent);
		text-transform: uppercase;
		letter-spacing: 0.04em;
	}
	.dot {
		width: 9px;
		height: 9px;
		border-radius: 50%;
		border: 1.5px solid currentColor;
		position: relative;
	}
	.dot::after {
		content: '';
		position: absolute;
		inset: 1.5px;
		border-radius: 50%;
		background: currentColor;
	}
	h2 {
		margin: 0;
		font-size: 32px;
		font-weight: 300;
		letter-spacing: -0.035em;
		line-height: 1.08;
		text-wrap: balance;
	}
	p {
		margin: 0;
		font-size: 16px;
		line-height: 1.5;
		color: var(--ink-2);
	}
	.lede {
		max-width: 34em;
	}

	/* 1. how it works */
	.pin,
	.pinbox {
		display: contents;
	}
	/* Phones with motion allowed: once pinscroll.ts has measured the cards it adds .pinned. The box
	   sticks under the header for --pin-dist of scrolling, the cards' own sideways overflow. */
	@media (max-width: 599px) and (prefers-reduced-motion: no-preference) {
		.pin:global(.pinned) {
			display: block;
		}
		/* the scroll room for the pin (a sticky box can't travel into its parent's padding) */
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
		padding: 14px;
		background: var(--card);
		border-radius: var(--radius-card);
		box-shadow: var(--shadow-soft);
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
		max-width: 40em;
	}

	/* 2. inside */
	.inside {
		display: flex;
		flex-direction: column;
		gap: 20px;
		padding: 20px;
		background: var(--card);
		border-radius: var(--radius-card);
		box-shadow: var(--shadow-card);
	}
	.map {
		gap: 0;
	}
	.map li {
		display: grid;
		grid-template-columns: 64px minmax(0, 1fr);
		grid-template-areas: 'fig idea' 'fig phys';
		column-gap: 14px;
		row-gap: 2px;
		align-items: center;
		padding: 14px 0;
		border-top: 1px solid var(--line);
	}
	.map li:first-child {
		border-top: none;
		padding-top: 0;
	}
	.idea {
		grid-area: idea;
		font-size: var(--t-lg);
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
	.map .open .idea,
	.map .open .phys {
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
	.proof {
		display: grid;
		grid-template-columns: auto 1fr;
		column-gap: 18px;
		row-gap: 12px;
		align-items: center;
		padding-top: 18px;
		border-top: 1px solid var(--line);
	}
	.obs {
		display: flex;
		flex-direction: column;
		gap: 12px;
		padding-top: 18px;
		border-top: 1px solid var(--line);
	}
	.obshead {
		font-size: 11px;
		text-transform: uppercase;
		letter-spacing: 0.04em;
		color: var(--muted);
	}
	.obsgrid {
		display: grid;
		grid-template-columns: 1fr;
		gap: 12px;
	}
	.ocard {
		background: var(--bg);
		border: 1px solid var(--line);
		border-radius: var(--radius-card-sm);
		padding: 14px 16px;
		display: flex;
		flex-direction: column;
		gap: 6px;
	}
	.onum {
		font-size: 24px;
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
		line-height: 1.48;
		color: var(--muted);
	}
	.curve {
		display: grid;
		grid-template-columns: 1fr;
		gap: 14px;
		align-items: center;
		padding-top: 18px;
		border-top: 1px solid var(--line);
	}
	.curvetext {
		display: flex;
		flex-direction: column;
		gap: 8px;
	}
	.curvesvg {
		width: 100%;
		max-width: 510px;
		height: auto;
		display: block;
		justify-self: center;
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
	.brokengrid {
		grid-template-columns: 1fr;
	}
	.casesgrid {
		display: grid;
		grid-template-columns: 1fr;
		gap: 16px;
	}
	.casecard {
		background: var(--card);
		border-radius: var(--radius-card);
		box-shadow: var(--shadow-soft);
		padding: 16px;
		display: flex;
		flex-direction: column;
		gap: 14px;
	}
	.caseboard {
		width: min(100%, 240px);
		align-self: center;
	}
	.casebody {
		display: flex;
		flex-direction: column;
		gap: 8px;
		align-items: flex-start;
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
	.big {
		font-size: 56px;
		font-weight: 300;
		letter-spacing: -0.04em;
		line-height: 1;
		color: var(--ink);
		font-variant-numeric: tabular-nums;
	}
	.big span {
		font-size: 0.5em;
		margin-left: 2px;
		color: var(--ink-2);
	}
	.prooftext {
		display: flex;
		flex-direction: column;
		gap: 8px;
		min-width: 0;
	}
	.proofline {
		font-size: var(--t-md);
		line-height: 1.45;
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
		grid-column: 1 / -1;
		font-size: var(--t-sm);
		line-height: 1.5;
		color: var(--muted);
	}
	.try {
		align-self: flex-start;
		min-height: 48px;
		padding: 0 22px;
		border-radius: var(--radius-pill);
		border: 1px solid var(--ink);
		background: var(--ink);
		color: var(--on-ink);
		font-size: 15px;
		font-weight: 500;
	}
	.try:hover {
		background: var(--ink-2);
	}

	/* 3. ledger */
	.keptrow {
		display: grid;
		grid-template-columns: 1fr;
		gap: 10px;
	}
	.kcard {
		background: var(--card);
		border-radius: var(--radius-card-sm);
		padding: 12px 16px;
		display: flex;
		flex-direction: column;
		gap: 6px;
		box-shadow: var(--shadow-soft);
	}
	.ct {
		font-size: var(--t-lg);
		color: var(--ink);
		line-height: 1.3;
	}
	.cn {
		font-size: var(--t-sm);
		color: var(--muted);
	}
	.badge {
		align-self: flex-start;
		font-family: var(--font-mono);
		font-size: 11px;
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
	}
	.badge.rejected,
	.badge.rejected-twice {
		background: none;
		color: var(--muted);
		border: 1px dashed var(--faint);
		padding: 2px 8px;
	}
	.cutrow {
		display: grid;
		grid-template-columns: 1fr;
		gap: 10px;
	}
	.ucard {
		border: 1px dashed var(--line-strong);
		border-radius: var(--radius-card);
		padding: 16px 18px 14px;
		display: flex;
		flex-direction: column;
		gap: 14px;
	}
	.uhead {
		display: flex;
		flex-direction: column;
		gap: 6px;
	}
	.unis {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
		gap: 10px;
	}
	.uni {
		display: flex;
		flex-direction: column;
		gap: 8px;
		padding: 8px 10px 2px;
		border-radius: var(--radius-card-sm);
		background: var(--card);
	}
	.unifoot {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: 0 8px;
		border-top: 1px solid var(--line);
	}
	.uname {
		font-size: var(--t-md);
		font-weight: 500;
	}
	.play {
		min-height: var(--tap);
		padding: 0 2px;
		border: none;
		background: none;
		color: var(--accent);
		font-size: var(--t-md);
		font-weight: 500;
	}
	.play:hover {
		text-decoration: underline;
	}

	/* 4. open source: a photo plate. The NASA photograph (Earthrise, AS17-152-23272) is set in two
	   tones from the tokens: black maps to --plate-lo, white to --plate-hi. The sky is pure black in the
	   original, so it comes out exactly the plate's background and the text sits on it, never on the
	   Moon or the Earth. Phone: text above the photo. From 700px: text left, photo right. */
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
		/* the plate mount: a thin rule just outside the plate */
		outline: 1px solid var(--line-strong);
		outline-offset: 5px;
		display: flex;
		flex-direction: column;
	}
	/* the plate's edge rule, drawn over the photo too */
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
	}
	.b1 {
		/* a light chip in both themes, so the star uses its light-ground colours */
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
	/* The photo window. --ex/--ey place the Earth's centre in the window; --s is the photo's width. */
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
		/* the Earth's centre in the photograph, as a fraction of its width and height */
		transform: translate(-47.5%, -58%);
		/* Duotone: a grey photo multiplied onto the light tone, then the dark tone screened on top.
		   Black becomes --plate-lo, white about --plate-hi. */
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
		/* contrast() also takes the film's near-black sky (at most 11/255) to pure black, so the sky
		   meets the plate with no seam */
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

	/* Phone: a tighter text block (balanced lines, one comfortable measure, even spacing), the three
	   buttons as one full-width Star plus two side by side, and a shorter photo window lifted towards
	   the text so the empty sky above the Earth stays small. The text never enters the window. */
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
			/* The Earth sits right of centre so the horizon climbs less across the window and meets the
			   right edge just below the window's top; the window is shorter than before. */
			aspect-ratio: 5 / 3;
			--s: 132%;
			--ex: 60%;
			--ey: 56%;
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
			/* sized by the text beside it; cqw/cqh below are this window's own width and height */
			container-type: size;
			--s: max(110cqw, 130cqh);
			--ex: 45%;
			--ey: 60%;
		}
		.keptrow {
			grid-template-columns: repeat(3, minmax(0, 1fr));
		}
		.unis {
			grid-template-columns: 1fr 1fr;
		}
	}

	@media (min-width: 900px) {
		.landing {
			padding: 0 48px;
		}
		.sec {
			padding: 88px 0;
			gap: 36px;
		}
		.head {
			display: grid;
			grid-template-columns: minmax(0, 1fr) minmax(0, 440px);
			grid-template-areas: 'eyebrow eyebrow' 'h2 lede';
			column-gap: 64px;
			row-gap: 16px;
			align-items: end;
		}
		.eyebrow {
			grid-area: eyebrow;
		}
		.head h2 {
			grid-area: h2;
		}
		.lede {
			grid-area: lede;
			font-size: 18px;
			line-height: 1.55;
		}
		h2 {
			font-size: 48px;
			letter-spacing: -0.04em;
			line-height: 1.05;
		}
		/* the cards and the worked example side by side under the heading */
		#how {
			display: grid;
			grid-template-columns: minmax(0, 1fr) 360px;
			column-gap: 20px;
			align-items: stretch;
		}
		#how .head,
		.namenote {
			grid-column: 1 / -1;
		}
		.exboard {
			width: min(100%, 300px);
		}
		.example {
			padding: 22px;
			justify-content: center;
		}
		.inside {
			display: grid;
			grid-template-columns: minmax(0, 1fr) auto;
			grid-template-areas: 'map map' 'obs obs' 'curve curve' 'proof try';
			column-gap: 48px;
			row-gap: 20px;
			padding: 32px;
		}
		.obs {
			grid-area: obs;
		}
		.curve {
			grid-area: curve;
			grid-template-columns: minmax(0, 1fr) minmax(0, 510px);
			gap: 32px;
		}
		.obsgrid {
			grid-template-columns: repeat(4, minmax(0, 1fr));
			gap: 14px;
		}
		.brokengrid {
			grid-template-columns: repeat(4, minmax(0, 1fr));
		}
		.casesgrid {
			grid-template-columns: repeat(3, minmax(0, 1fr));
			gap: 20px;
		}
		.map {
			grid-area: map;
		}
		.map li {
			grid-template-columns: minmax(0, 0.8fr) 72px minmax(0, 1.4fr);
			grid-template-areas: 'idea fig phys';
			column-gap: 24px;
		}
		.proof {
			grid-area: proof;
		}
		.big {
			font-size: 76px;
		}
		.try {
			grid-area: try;
			align-self: end;
			justify-self: start;
		}
		.keptrow {
			gap: 16px;
		}
		.kcard {
			padding: 22px;
		}
		.cutrow {
			grid-template-columns: 1fr 2fr;
			gap: 16px;
		}
		.ucard {
			padding: 22px;
		}
		.ucard:not(.wide) .unis {
			grid-template-columns: 1fr;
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
			height: 120px;
			padding: 0;
		}
	}
</style>
