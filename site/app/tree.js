// The experiment on game trees: a picture of who moves when, and what everybody would do.
"use strict";

const Tree = {
  names: { ultimatum: "Take it or leave it", entry: "A newcomer in the market", centipede: "A growing pot", poker: "One-card poker" },
  traits: { envy: ["Envy", 0, 1.5, "doesn't care", "hates being behind"], guilt: ["Guilt", 0, 1.5, "doesn't care", "hates being ahead"],
    theta: ["Kindness θ", -1, 1, "spiteful", "kind"] },

  route: (path) => (path.length > 1 && path.every((x) => x === path[0]) ? `always ${path[0]}` : path.join(" → ")),

  /** Left to right. Thick lines: what people would do at each point; green: where it ends. */
  picture(t) {
    const deep = Math.max(...t.nodes.map((x) => x.depth)), W = Math.max(82, Math.min(148, 490 / deep));   // fits a desktop lab
    const H = 46, kids = t.nodes.map(() => []), at = [], ns = "http://www.w3.org/2000/svg";
    t.nodes.forEach((x, k) => x.parent >= 0 && kids[x.parent].push(k));
    let row = 0;
    const place = (k, depth) => {
      kids[k].forEach((c) => place(c, depth + 1));
      at[k] = [24 + depth * W, kids[k].length ? (at[kids[k][0]][1] + at[kids[k].at(-1)][1]) / 2 : 40 + H * row++];
    };
    place(0, 0);
    const width = Math.max(...at.map(([x]) => x)) + 110, height = 24 + H * row + 6;
    const s = (tag, attrs, text) => {
      const node = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
      if (text !== undefined) node.textContent = text;
      return node;
    };
    const svg = s("svg", { class: "tree", width, height, viewBox: `0 0 ${width} ${height}`, role: "img",
      "aria-label": "Game tree. " + t.ends.map((e) => `${pct(e.prob)}: ${e.path.join(", ")}`).join("; ") });
    for (const same of t.together) {                           // what somebody cannot tell apart
      const [a, b] = [at[same[0]], at[same.at(-1)]];
      svg.append(s("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: "unsure" }));
    }
    const order = t.nodes.map((x, k) => k).filter((k) => k > 0).sort((a, b) => (t.nodes[a].prob > 0) - (t.nodes[b].prob > 0));
    for (const k of order) {
      const x = t.nodes[k], [x0, y0] = at[x.parent], [x1, y1] = at[k];
      svg.append(s("path", { d: `M${x0},${y0} L${x0 + 34},${y1} L${x1},${y1}`, class: `move${x.prob > 0 ? " would" : ""}` }));
      svg.append(s("text", { x: x0 + 40, y: y1 - 6, class: x.prob > 0 ? "would" : "" }, x.action + (x.prob > 0 && x.prob < 1 ? ` ${pct(x.prob)}` : "")));
    }
    t.nodes.forEach((x, k) => {
      const [cx, cy] = at[k];
      if (x.payoffs) {
        if (x.reach > 0) svg.append(s("rect", { x: cx - 4, y: cy - 14, width: 100, height: 28, rx: 7, class: "reached" }));
        x.payoffs.forEach((v, i) => {
          svg.append(s("circle", { cx: cx + 8 + 48 * i, cy, r: 3.5, class: "ab"[i] }), s("text", { x: cx + 16 + 48 * i, y: cy + 5, class: "pay" }, num(v)));
        });
      } else if (x.player < 0) svg.append(s("rect", { x: cx - 7, y: cy - 7, width: 14, height: 14, class: "luck" }));
      else svg.append(s("circle", { cx, cy, r: 9, class: "ab"[x.player] }));
    });
    return el("div", { class: "scroll", tabindex: 0, role: "group", "aria-label": "Game tree, scrolls sideways" }, svg);
  },

  show(box, t) {
    const [e] = t.ends, luck = t.ends.length > 1;
    const gets = t.players.map((p) => `${p} gets ${num(t.payoffs[p])}`).join(", ");
    put(box,
      el("p", { class: "verdict" }, luck ? "It depends on luck and on bluffing." : `It ends with: ${Tree.route(e.path)}.`),
      el("p", { class: "detail" }, `${gets}${luck ? " on average" : ""}.`),
      el("p", { class: "hint legend" }, t.players.map((p, i) => [el("i", { class: `dot ${"ab"[i]}` }), `${p} `]), t.nodes.some((x) => x.player === -1) && "■ luck "),
      Tree.picture(t),
      el("p", { class: "hint" }, "Thick lines: what each would do if it came to that. Green: where it ends.",
        t.together.length > 0 && " Dashed: they can't tell these apart.",
        t.count > 1 && ` A tie: ${t.count} different plans work, this is one of them.`),
      t.doubts.length > 0 && el("p", { class: "verdict" }, "Don't believe them"),
      t.doubts.length > 0 && el("ul", { class: "facts" }, t.doubts.map((d) => el("li", {},
        `“${d.player} would choose ${d.says}${d.at === "start" ? "" : ` ${d.at.replaceAll(" > ", ", ")}`}.” No: when it comes to that, ${d.would_do} is worth ${num(d.gain)} more to them.`))),
      t.odd && el("p", { class: "hint" }, "Guilt of 1 or more is unusual: these people would rather destroy their lead than keep it."));
  },

  mount(lab) {
    const state = { name: "ultimatum", what: "envy" }, fields = el("div", { class: "fields" }), body = el("div");
    let turn = 0;
    const load = async () => {
      const now = ++turn, { name, what } = state, box = el("div"), hidden = name === "poker";
      put(fields, select("Situation", Object.entries(Tree.names), name, (v) => { state.name = v; load(); }),
        !hidden && select("What moves", [["envy", "envy: I mind being behind"], ["guilt", "guilt: I mind being ahead"], ["theta", "kindness: I care about you"]], what, (v) => { state.what = v; load(); }));
      try {
        if (hidden) {
          const t = await Py.call("tree_at", name, what, 0);
          if (now === turn) { Tree.show(box, t); put(body, box); }
          return;
        }
        const [label, low, high, ...ends] = Tree.traits[what], sweep = await Py.call("tree_moves", name, what, low, high);
        if (now !== turn) return;
        const segments = sweep.segments.map((x) => ({ ...x, label: x.equilibria.length > 1 ? "a tie" : Tree.route(x.equilibria[0].outcomes[0].path) }));
        const ask = latest((v) => Py.call("tree_at", name, what, v), (t) => Tree.show(box, t), trouble(box));
        const chart = bandChart({ label, low, high, value: 0, segments, ends, oninput: ask });
        put(body, chart.node, box, rangeTable([label, "It ends with"], segments, num, (x) => [x.label]));
        chart.update();
      } catch (e) { if (now === turn) trouble(body)(e); }
    };
    body.append(el("p", { class: "hint" }, "Starting…"));
    lab.append(fields, body);
    return load();
  },
};
