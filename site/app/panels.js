// The interactive panels. Experiments show them with a story, the playground with your game.
"use strict";

const same = (p, q) => p.length === q.length && p.every((x, i) => x === q[i]);
const cellsOf = (g) => g.strategies[0].flatMap((_, a) => g.strategies[1].map((_, b) => [a, b]));
const nameOf = (g, p) => p.map((s, i) => (typeof s === "number" ? g.strategies[i][s] : s));
const both = (p) => (p[0] === p[1] ? `both ${p[0]}` : `${p[0]} / ${p[1]}`);
const outcomes = (ps) => (ps.length === 0 ? "nothing settles" : ps.length === 1 ? both(ps[0]) : `${ps.length} stable outcomes`);

function purelyStable(g) {
  const U = g.payoffs, rows = g.strategies[0].length, cols = g.strategies[1].length;
  const bestA = (a, b) => U[a][b][0] >= Math.max(...Array.from({ length: rows }, (_, x) => U[x][b][0])) - 1e-9;
  const bestB = (a, b) => U[a][b][1] >= Math.max(...Array.from({ length: cols }, (_, y) => U[a][y][1])) - 1e-9;
  return { bestA, bestB };
}

/** The payoff table. Underlines mark best answers; ``felt`` is the table people act on. */
function matrixView(g, felt = g) {
  const { bestA, bestB } = purelyStable(felt);
  const pay = (v, who, best) => el("span", { class: `pay ${who}${best ? " best" : ""}` }, num(v));
  return el("div", { class: "scroll" }, el("table", { class: "matrix" },
    el("tr", {}, el("td"), g.strategies[1].map((s, b) => el("th", { scope: "col" },
      b === 0 && [el("i", { class: "dot b" }), `${g.players[1]}: `], s))),
    g.strategies[0].map((s, a) => el("tr", {},
      el("th", { scope: "row" }, a === 0 && [el("i", { class: "dot a" }), `${g.players[0]}: `], s),
      g.strategies[1].map((_, b) => {
        const stable = bestA(a, b) && bestB(a, b), [u, v] = g.payoffs[a][b];
        return el("td", { class: stable ? "stable" : null }, el("div", { class: "pair" }, pay(u, "a", bestA(a, b)), pay(v, "b", bestB(a, b))),
          stable && el("span", { class: "tagline" }, "stable"));
      })))));
}

/** A strip of ranges with a slider underneath. */
function bandChart({ label, low, high, step = 0.01, value, segments, ends, format = num, oninput }) {
  const at = (x) => (100 * (x - low)) / (high - low);
  const out = el("output"), strip = el("div", { class: "strip", "aria-hidden": "true" });
  const parts = segments.map((s) => {
    const d = el("div", { class: "seg", title: `${format(s.from)} to ${format(s.to)}: ${s.label}` }, at(s.to) - at(s.from) > 9 ? s.label : "");
    d.style.left = at(s.from) + "%"; d.style.width = at(s.to) - at(s.from) + "%";
    strip.append(d);
    return d;
  });
  const slider = el("input", { type: "range", min: low, max: high, step, "aria-label": label });
  slider.value = value;
  const update = () => {
    const x = Number(slider.value);
    out.textContent = format(x);
    const k = Math.max(0, segments.findIndex((s) => x <= s.to + 1e-9));
    parts.forEach((d, i) => d.classList.toggle("on", i === k));
    slider.setAttribute("aria-valuetext", `${format(x)}: ${segments[k]?.label}`);
    oninput(x, segments[k]);
  };
  slider.addEventListener("input", update);
  const node = el("div", { class: "band-chart" }, el("div", { class: "band-head" }, el("span", {}, label), out), strip, slider,
    el("div", { class: "ends" }, ends.map((e) => el("span", {}, e))));
  return { node, update };
}

const rangeTable = (head, segments, format, cells) => el("details", {}, el("summary", {}, "All ranges"),
  el("table", {}, el("tr", {}, head.map((h) => el("th", {}, h))),
    segments.map((s) => el("tr", {}, el("td", {}, `${format(s.from)} to ${format(s.to)}`), cells(s).map((c) => el("td", {}, c))))));

function payoffPlot(g, r) {
  const W = 520, H = 340, L = 44, R = 130, T = 16, B = 40;
  const P = r.outcomes.map((o) => o.payoffs), all = [...P, Object.values(r.disagreement)];
  const span = (i) => { const v = all.map((p) => p[i]), lo = Math.min(...v), hi = Math.max(...v), pad = (hi - lo || 1) * 0.12; return [lo - pad, hi + pad]; };
  const [x0, x1] = span(0), [y0, y1] = span(1);
  const X = (x) => L + ((x - x0) / (x1 - x0)) * (W - L - R), Y = (y) => H - B - ((y - y0) / (y1 - y0)) * (H - T - B);
  const ticks = (lo, hi) => { const raw = (hi - lo) / 4, mag = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 5, 10].map((m) => m * mag).find((m) => m >= raw);
    return Array.from({ length: 12 }, (_, i) => (Math.ceil(lo / s) + i) * s).filter((t) => t <= hi); };
  const path = (ps) => ps.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ");
  const d = Object.values(r.disagreement), v = Object.values(r.payoffs);
  const seen = new Map();
  r.outcomes.forEach((o) => { const k = o.payoffs.join(); seen.set(k, [...(seen.get(k) || []), o.profile.join(" / ")]); });
  return el("svg", { class: "plot", viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `${g.players[0]} gets ${num(v[0])}, ${g.players[1]} gets ${num(v[1])}` },
  ticks(x0, x1).map((t) => [el("line", { class: "gridline", x1: X(t), x2: X(t), y1: T, y2: H - B }), el("text", { class: "soft", x: X(t), y: H - B + 15, "text-anchor": "middle" }, num(t))]),
  ticks(y0, y1).map((t) => [el("line", { class: "gridline", x1: L, x2: W - R, y1: Y(t), y2: Y(t) }), el("text", { class: "soft", x: L - 6, y: Y(t) + 4, "text-anchor": "end" }, num(t))]),
  el("circle", { cx: L + 6, cy: H - 9, r: 5, fill: "var(--a)" }), el("text", { x: L + 16, y: H - 5 }, `${g.players[0]} gets →`),
  el("circle", { cx: 12, cy: T - 4, r: 5, fill: "var(--b)" }), el("text", { x: 22, y: T }, `↑ ${g.players[1]} gets`),
  el("polygon", { class: "hull", points: path(r.hull) }),
  el("line", { class: "fallback", x1: X(d[0]), x2: X(d[0]), y1: T, y2: H - B }), el("line", { class: "fallback", x1: L, x2: W - R, y1: Y(d[1]), y2: Y(d[1]) }),
  el("polyline", { class: "frontier", points: path(r.frontier) }),
  [...seen].map(([k, names]) => { const p = k.split(",").map(Number), name = names.length > 1 ? `${names.length} outcomes` : names[0];
    return el("g", {}, el("circle", { class: "point", cx: X(p[0]), cy: Y(p[1]), r: 5 }, el("title", {}, `${names.join(", ")}: ${num(p[0])}, ${num(p[1])}`)),
      seen.size <= 6 && el("text", { class: "soft", x: X(p[0]) + 9, y: Y(p[1]) + (Y(p[1]) < H / 2 ? -10 : 18) }, name.length > 24 ? name.slice(0, 23) + "…" : name)); }),
  el("circle", { class: "deal", cx: X(v[0]), cy: Y(v[1]), r: 8 }, el("title", {}, `The deal: ${num(v[0])}, ${num(v[1])}`)));
}

function bars(entries) {
  return el("div", { class: "bars" }, entries.map(([name, p]) => {
    const fill = el("div", { class: "fill" });
    fill.style.width = 100 * p + "%";
    return [el("span", {}, name), el("div", { class: "track" }, fill), el("span", { class: "value" }, pct(p))];
  }));
}

// ---------------------------------------------------------------- panels
// Each takes (root, game, state): state keeps the controls while the game is edited.

const trouble = (box) => (e) => put(box, el("p", { class: "error" }, e.message));

/** What happens when people act on the ``adjusted`` payoffs but receive the real ones. */
function felt(box, g, r) {
  const ps = r.pure_nash;
  put(box, el("p", { class: "verdict" }, ps.length ? `Stable: ${ps.map((e) => both(e.profile)).join("; ")}.` : "No stable outcome without randomness."),
    el("p", { class: "detail" }, ps.length ? ps.map((e) => `${g.players[0]} gets ${num(e.payoffs[g.players[0]])}, ${g.players[1]} gets ${num(e.payoffs[g.players[1]])}`).join("; ") + "." : "Each keeps second-guessing the other."),
    matrixView(g, r.adjusted),
    r.note && el("p", { class: "hint" }, "Guilt of 1 or more is unusual: these people would rather destroy their lead than keep it."),
    el("p", { class: "hint" }, "Numbers: what people really get. Underlined: what they prefer, given how they feel about it."));
}

const Panels = {
  solve: {
    title: "Solve",
    python: () => "print(ip.to_markdown(ip.analyze(game)))",
    async show(root, g) {
      const r = await Py.call("solve", g);
      const plays = (x) => Object.entries(x).map(([s, p]) => (p > 0.9995 ? s : `${s} ${pct(p)}`)).join(", ");
      const head = r.pure.length === 1 ? `One stable outcome: ${both(r.pure[0])}.`
        : r.pure.length ? `${r.pure.length} stable outcomes: ${r.pure.map(both).join("; ")}.` : "No stable outcome without randomness.";
      put(root, matrixView(g),
        el("p", { class: "verdict" }, head),
        el("p", { class: "detail" }, "Underlined numbers are best answers to the other's choice."),
        el("ul", { class: "facts" },
          r.eliminated.map((c) => el("li", {}, `${c.player} never plays ${c.strategy}: ${plays(c.by)} is better by at least ${num(c.margin)}${c.round > 1 ? ", once the earlier steps are clear" : ""}.`)),
          (r.mixed || []).map((m) => el("li", {}, `Mixed equilibrium: ${g.players[0]} plays ${plays(m.plays[0])}; ${g.players[1]} plays ${plays(m.plays[1])}. They expect ${num(m.payoffs[0])} and ${num(m.payoffs[1])}.`)),
          r.mixed === null && el("li", {}, "Too many choices to list mixed equilibria here; use the Python package."),
          el("li", {}, `Nobody can do better without hurting the other: ${r.pareto.map(both).join("; ")}.`),
          el("li", {}, `Guaranteed on their own: ${g.players[0]} ${num(r.maxmin[0])}, ${g.players[1]} ${num(r.maxmin[1])}.`),
          el("li", {}, `With a trusted go-between they could reach ${num(r.correlated.payoffs[0])} and ${num(r.correlated.payoffs[1])}.`)));
    },
  },

  traits: {
    title: "Kindness",
    python: (g, s) => `ip.trait_sweep(game, -1, 1.5)            # where behaviour changes\nip.trait_equilibria(game, theta=${s.theta ?? 0})`,
    async show(root, g, s, changed) {
      s.theta ??= 0;
      const sweep = await Py.call("traits", g, -1, 1.5);
      const segments = sweep.segments.map((x) => ({ ...x, label: outcomes(x.pure_nash) }));
      const box = el("div");
      const ask = latest((t) => Py.call("traits_at", g, t), (r) => felt(box, g, r), trouble(box));
      const chart = bandChart({ label: "Kindness θ", low: -1, high: 1.5, value: s.theta, segments, ends: ["spiteful", "kinder to others than to themselves"],
        oninput: (t) => { s.theta = t; changed?.(); ask(t); } });
      put(root, chart.node, box, rangeTable(["θ", "Stable outcomes"], segments, num, (x) => [x.pure_nash.map(both).join("; ") || "none"]));
      chart.update();
    },
  },

  fairness: {
    title: "Fairness",
    python: (g, s) => {
      const what = s.what || "guilt", other = what === "envy" ? "guilt" : "envy", set = `${other}=${s.other ?? 0}`;
      return `ip.trait_sweep(game, 0, 1.5, what="${what}", ${set})\nip.trait_equilibria(game, ${what}=${s.level ?? 0}, ${set})`;
    },
    async show(root, g, s, changed) {
      s.what ??= "guilt"; s.other ??= 0; s.level ??= 0;
      const area = el("div");
      const redraw = async () => {
        const sweep = await Py.call("fairness", g, s.what, s.other), box = el("div");
        const segments = sweep.segments.map((x) => ({ ...x, label: outcomes(x.pure_nash) }));
        const ask = latest((t) => Py.call("fairness_at", g, s.what === "envy" ? t : s.other, s.what === "envy" ? s.other : t), (r) => felt(box, g, r), trouble(box));
        const chart = bandChart({ label: s.what === "envy" ? "Envy" : "Guilt", low: 0, high: 1.5, value: s.level, segments,
          ends: ["doesn't care", s.what === "envy" ? "hates being behind" : "hates being ahead"], oninput: (t) => { s.level = t; changed?.(); ask(t); } });
        put(area, chart.node, box, rangeTable([s.what === "envy" ? "Envy" : "Guilt", "Stable outcomes"], segments, num, (x) => [x.pure_nash.map(both).join("; ") || "none"]));
        chart.update();
      };
      const go = () => redraw().catch(trouble(area));
      put(root, el("div", { class: "fields" },
        select("What moves", [["guilt", "guilt: I mind being ahead"], ["envy", "envy: I mind being behind"]], s.what, (v) => { s.what = v; go(); }),
        select("The other one stays at", [["0", "0"], ["0.25", "0.25"], ["0.5", "0.5"], ["1", "1"]], String(s.other), (v) => { s.other = Number(v); go(); })), area);
      await redraw();
    },
  },

  trust: {
    title: "Trust",
    python: (g, s) => {
      const type = (i) => `[{"name": "generous", "theta": ${s.theta ?? 0.8}${s.grudge >= 0 && g.strategies[1 - i][s.grudge] !== undefined ? `, "rules": [{"when": {${JSON.stringify(g.players[1 - i])}: ${JSON.stringify(g.strategies[1 - i][s.grudge])}}, "theta": 0}]` : ""}},\n     {"name": "selfish", "theta": 0}]`;
      return `types = [\n    ${type(0)},\n    ${type(1)}]\nip.belief_sweep(ip.unknown_traits(game, types), "generous")`;
    },
    async show(root, g, s, changed) {
      s.theta ??= 0.8; s.q ??= 0.5;
      const k = Math.max(...g.strategies.map((x) => x.length));
      if (s.grudge === undefined || s.grudge >= k) s.grudge = k - 1;
      const box = el("div");
      const redraw = async () => {
        const r = await Py.call("trust", g, s.theta, s.grudge < 0 ? null : s.grudge);
        const line = (plan, i) => { const x = plan[g.players[i]]; return x.generous === x.selfish ? `${g.players[i]} always plays ${x.generous}` : `${g.players[i]} plays ${x.generous} if generous, ${x.selfish} if selfish`; };
        const short = (e) => (g.players.every((p) => e[p].generous === e[p].selfish) ? both(g.players.map((p) => e[p].generous)) : "type matters");
        const segments = r.segments.map((x) => ({ ...x, label: x.pure.length === 1 ? short(x.pure[0]) : x.pure.length ? `${x.pure.length} stable outcomes` : "nothing settles" }));
        const out = el("div");
        const chart = bandChart({ label: "Share of generous people", low: 0, high: 1, value: s.q, segments, format: pct, ends: ["everyone is selfish", "everyone is generous"],
          oninput: (q, seg) => { s.q = q; changed?.();
            put(out, el("p", { class: "verdict" }, seg.pure.length === 0 ? "No stable outcome without randomness." : seg.pure.length === 1 ? "One stable outcome:" : `${seg.pure.length} stable outcomes. Which one happens is up to expectations:`),
              el("ul", { class: "facts" }, seg.pure.map((e) => el("li", {}, line(e, 0) + "; " + line(e, 1) + ".")))); } });
        put(box, chart.node, out,
          r.thresholds.length ? el("p", { class: "detail" }, `Behaviour changes at ${r.thresholds.map(pct).join(" and ")}.`) : el("p", { class: "detail" }, "The odds make no difference here."),
          rangeTable(["Share", "Stable outcomes"], segments, pct, (x) => [x.pure.map((e) => line(e, 0) + "; " + line(e, 1)).join(" — or — ") || "none"]));
        chart.update();
      };
      const go = () => redraw().catch(trouble(box));
      const at = (j) => { const [a, b] = [g.strategies[0][j], g.strategies[1][j]]; return a === b || !b ? a : !a ? b : `${a} / ${b}`; };
      put(root, el("div", { class: "fields" },
        select("Generous people care", [["0.5", "a bit (θ = 0.5)"], ["0.8", "a lot (θ = 0.8)"], ["1", "equally (θ = 1)"], ["1.5", "more than for themselves (θ = 1.5)"]], String(s.theta), (v) => { s.theta = Number(v); go(); }),
        select("…but not when the other plays", [["-1", "(no matter what)"], ...Array.from({ length: k }, (_, j) => [String(j), at(j)])], String(s.grudge), (v) => { s.grudge = Number(v); go(); })), box);
      await redraw();
    },
  },

  patience: {
    title: "Patience",
    python: (g, s) => `target = ${JSON.stringify(nameOf(g, s.target || [0, 0]))}\nip.critical_discount(game, target)\nip.patience_sweep(game, ${JSON.stringify(s.strategy || "tit_for_tat")}, target, punishment=${JSON.stringify(nameOf(g, s.punishment || [0, 0]))}${s.strategy === "grim_trigger" && s.rounds ? `, punish_rounds=${s.rounds}` : ""})`,
    async show(root, g, s, changed) {
      const cells = cellsOf(g), { bestA, bestB } = purelyStable(g), ok = (p) => p && p[0] < g.strategies[0].length && p[1] < g.strategies[1].length;
      const total = (p) => g.payoffs[p[0]][p[1]][0] + g.payoffs[p[0]][p[1]][1];
      if (!ok(s.target)) s.target = cells.reduce((x, y) => (total(y) > total(x) + 1e-9 ? y : x));
      if (!ok(s.punishment)) s.punishment = cells.filter((p) => bestA(...p) && bestB(...p)).sort((x, y) => total(x) - total(y))[0] || cells.reduce((x, y) => (total(y) < total(x) ? y : x));
      s.strategy ??= "tit_for_tat"; s.delta ??= 0.5;
      const box = el("div");
      const redraw = async () => {
        const rounds = s.strategy === "grim_trigger" ? s.rounds || null : null;
        const args = [g, s.strategy, s.target, s.punishment, rounds];
        const r = await Py.call("patience", ...args);
        const segments = r.sweep.segments.map((x) => ({ ...x, label: !x.nash ? "falls apart" : x.subgame_perfect ? "works" : "works, empty threat" }));
        const out = el("div");
        const ask = latest((d) => Py.call("patience_at", ...args, d), (a, d) => {
          const gain = Object.entries(a.deviation_gain).sort((x, y) => y[1] - x[1])[0], w = a.weak_point;
          put(out, el("p", { class: "verdict" }, !a.nash ? "It falls apart." : a.subgame_perfect ? "It works, and the threat is believable." : "It works, but the threat is empty."),
            el("p", { class: "detail" }, !a.nash ? `${gain[0]} can gain ${num(gain[1])} per round by cheating.`
              : w ? `Nobody cheats first. But at a moment that calls for ${both(w.when_play_should_be)}, ${w.player} would rather play ${w.prefers}.` : "Nobody gains by cheating, not even after things have gone wrong."),
            el("p", { class: "detail" }, `If everyone sticks to it: ${a.path.start.map(both).concat(a.path.cycle.map(both)).join(", then ")}, forever. ${g.players[0]} gets ${num(a.payoffs[g.players[0]])} per round and ${g.players[1]} ${num(a.payoffs[g.players[1]])}.`));
        }, trouble(out));
        const chart = bandChart({ label: "Patience δ", low: 0, high: 0.99, value: s.delta, segments, ends: ["only today counts", "the future counts almost as much"],
          oninput: (d) => { s.delta = d; changed?.(); ask(d); } });
        const c = r.critical;
        put(box, chart.node, out,
          el("p", { class: "hint" }, c.necessary === null ? `No strategy at all can sustain “${both(c.profile)}”.`
            : c.necessary <= 0 ? `“${both(c.profile)}” is stable even without a future.`
              : `Below patience ${num(c.necessary)}, no strategy at all can sustain “${both(c.profile)}”.`),
          r.sweep.isolated.map((p) => el("p", { class: "hint" }, p.subgame_perfect ? `Only at exactly ${num(p.at)} is the threat believable.` : `It also works at exactly ${num(p.at)}.`)),
          rangeTable(["δ", "Nobody cheats", "Threat believable"], segments, num, (x) => [x.nash ? "yes" : "no", x.subgame_perfect ? "yes" : "no"]));
        chart.update();
      };
      const go = () => redraw().catch(trouble(box));
      const opts = cells.map((p) => [p.join(), both(nameOf(g, p))]), pick = (key) => (v) => { s[key] = v.split(",").map(Number); go(); };
      const forgive = select("Punishment lasts", [["0", "forever"], ["1", "1 round"], ["2", "2 rounds"], ["3", "3 rounds"], ["5", "5 rounds"]], String(s.rounds || 0), (v) => { s.rounds = Number(v); go(); });
      forgive.hidden = s.strategy !== "grim_trigger";
      put(root, el("div", { class: "fields" },
        select("Strategy", [["tit_for_tat", "Tit-for-tat"], ["grim_trigger", "Grim trigger"], ["win_stay_lose_shift", "Win-stay, lose-shift"]], s.strategy, (v) => { s.strategy = v; forgive.hidden = v !== "grim_trigger"; go(); }),
        forgive, select("Aim for", opts, s.target.join(), pick("target")), select("Punish with", opts, s.punishment.join(), pick("punishment"))), box);
      await redraw();
    },
  },

  split: {
    title: "Split the gains",
    python: (g, s) => `ip.bargaining_solution(game, ${JSON.stringify(s.rule || "nash")}, alpha=${s.alpha ?? 0.5}, over=${JSON.stringify(s.over || "hull")})`,
    async show(root, g, s, changed) {
      s.alpha ??= 0.5; s.rule ??= "nash"; s.over ??= "hull";
      const box = el("div");
      const ask = latest((a) => Py.call("bargain", g, s.rule, s.over, a), (r) => {
        const [A, B] = g.players, mix = Object.entries(r.distribution).sort((x, y) => y[1] - x[1]);
        const nothing = Math.max(...Object.values(r.gains)) < 1e-6;
        put(box, el("p", { class: "verdict" }, `${A} gets ${num(r.payoffs[A])}, ${B} gets ${num(r.payoffs[B])}.`),
          el("p", { class: "detail" }, nothing ? "There is nothing to gain from an agreement."
            : `Without a deal: ${num(r.disagreement[A])} and ${num(r.disagreement[B])} (dashed lines). They agree on ${mix.map(([k, p]) => (p > 0.9995 ? "" : pct(p) + " ") + both(k.split(" , "))).join(", ")}.`),
          payoffPlot(g, r),
          el("p", { class: "hint" }, "Shaded: everything a lottery over outcomes can reach. Line: the best they can reach together under these rules. Dot: the deal."));
      }, trouble(box));
      const chart = bandChart({ label: `Bargaining power of ${g.players[0]}`, low: 0, high: 1, value: s.alpha, format: pct,
        segments: [{ from: 0, to: 0.495, label: `${g.players[1]} is stronger` }, { from: 0.495, to: 0.505, label: "equal power" }, { from: 0.505, to: 1, label: `${g.players[0]} is stronger` }],
        ends: [`${g.players[1]} decides`, `${g.players[0]} decides`], oninput: (a) => { s.alpha = a; changed?.(); ask(a); } });
      put(root, el("div", { class: "fields" },
        select("Fairness rule", [["nash", "Nash: biggest product of gains"], ["kalai_smorodinsky", "Kalai–Smorodinsky: same share of the best possible"], ["egalitarian", "Egalitarian: equal gains"]], s.rule, (v) => { s.rule = v; changed?.(); ask(s.alpha); }),
        select("They can use", [["hull", "contracts"], ["CE", "no contracts, only a trusted signal"]], s.over, (v) => { s.over = v; changed?.(); ask(s.alpha); })), chart.node, box);
      chart.update();
    },
  },
};

function showPython(state) {
  const box = document.getElementById("py-state");
  Py.onState((s, note) => {
    box.textContent = s === "loading" ? `${note} This takes a few seconds, only once.` : note;
    box.classList.toggle("failed", s === "failed");
  });
}
