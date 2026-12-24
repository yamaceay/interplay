"use strict";
{
  const $ = (id) => document.getElementById(id);
  const MAX = 6, DEFAULT = { players: ["Ada", "Ben"], strategies: [["Premium", "Discount"], ["Premium", "Discount"]], payoffs: [[[6, 6], [2, 7]], [[7, 2], [3, 3]]] };
  let game = structuredClone(DEFAULT), tab = "solve", library = {}, picked = "", turn = 0;
  const state = Object.fromEntries(Object.keys(Panels).map((k) => [k, {}]));

  function problem(g) {
    if (g.players[0] === g.players[1]) return "The two players need different names.";
    if ([...g.players, ...g.strategies.flat()].some((s) => !s.trim())) return "Every player and choice needs a name.";
    if (g.strategies.some((s) => new Set(s).size < s.length)) return "A player's choices need different names.";
    if (g.payoffs.flat(2).some((x) => !Number.isFinite(x) || Math.abs(x) > 1e6)) return "Every cell needs two numbers (up to a million).";
    return "";
  }

  function editor() {
    const name = (get, set, label) => el("input", { type: "text", maxlength: 30, value: get(), "aria-label": label, oninput: (e) => { set(e.target.value); edited(); } });
    const pay = (a, b, i) => el("input", { type: "number", step: "any", class: "ab"[i], value: game.payoffs[a][b][i],
      "aria-label": `${game.players[i]} gets, when ${game.strategies[0][a]} meets ${game.strategies[1][b]}`,
      oninput: (e) => { game.payoffs[a][b][i] = e.target.value === "" ? NaN : Number(e.target.value); edited(); } });
    put($("table"), 
      el("div", { class: "fields" }, [0, 1].map((i) => el("label", { class: "field" },
        el("span", {}, el("i", { class: "dot " + "ab"[i] }), i ? "Column player" : "Row player"), name(() => game.players[i], (v) => { game.players[i] = v; }, i ? "Column player" : "Row player")))),
      el("table", { class: "matrix" },
        el("tr", {}, el("td"), game.strategies[1].map((_, b) => el("th", {}, name(() => game.strategies[1][b], (v) => { game.strategies[1][b] = v; }, `Column choice ${b + 1}`)))),
        game.strategies[0].map((_, a) => el("tr", {},
          el("th", {}, name(() => game.strategies[0][a], (v) => { game.strategies[0][a] = v; }, `Row choice ${a + 1}`)),
          game.strategies[1].map((_, b) => el("td", {}, el("div", { class: "pair" }, pay(a, b, 0), pay(a, b, 1))))))));
    const [m, n] = game.strategies.map((s) => s.length);
    const fresh = (s) => { let k = s.length + 1; while (s.includes(`Choice ${k}`)) k++; return `Choice ${k}`; };
    const change = (f) => () => { f(); edited(); editor(); };
    const button = (text, on, f) => el("button", { class: "button small", disabled: !on, onclick: change(f) }, text);
    put($("shape"), 
      button("Add row", m < MAX, () => { game.strategies[0].push(fresh(game.strategies[0])); game.payoffs.push(game.strategies[1].map(() => [0, 0])); }),
      button("Remove row", m > 1, () => { game.strategies[0].pop(); game.payoffs.pop(); }),
      button("Add column", n < MAX, () => { game.strategies[1].push(fresh(game.strategies[1])); game.payoffs.forEach((r) => r.push([0, 0])); }),
      button("Remove column", n > 1, () => { game.strategies[1].pop(); game.payoffs.forEach((r) => r.pop()); }));
  }

  const link = () => "#" + encodeURIComponent(JSON.stringify({ ...game, tab }));
  let timer = 0;
  function edited() {
    picked = "";
    picker();
    clearTimeout(timer);
    timer = setTimeout(refresh, 300);
  }

  function python() {
    $("python").textContent = `import interplay as ip\n\ngame, _ = ip.load_game(${JSON.stringify(game)})\n${Panels[tab].python(game, state[tab])}`;
  }

  async function refresh() {
    const wrong = problem(game), mine = ++turn;
    $("status").textContent = wrong;
    $("status").classList.toggle("error", !!wrong);
    $("panel").classList.toggle("stale", !!wrong);
    if (wrong) return;
    history.replaceState(null, "", link());
    python();
    // draw into a fresh node, so a slow answer about the previous game can't overwrite this one
    const box = el("div");
    try { await Panels[tab].show(box, structuredClone(game), state[tab], () => { if (mine === turn) python(); }); }
    catch (e) { trouble(box)(e); }
    if (mine === turn) { put($("panel"), box); python(); }
  }

  function tabs() {
    put($("tabs"), ...Object.entries(Panels).map(([k, p]) => el("button", { role: "tab", "aria-selected": String(k === tab), "aria-controls": "panel",
      onclick: () => { tab = k; tabs(); refresh(); $("tabs").querySelector("[aria-selected=true]").focus(); } }, p.title)));
  }

  function picker() {
    put($("picker"), el("div", { class: "fields" }, select("Start from", [["", "your game"], ["price_war", "price war"], ...Object.keys(library).map((n) => [n, words(n)])], picked, (n) => {
      if (!n) return;
      game = structuredClone(n === "price_war" ? DEFAULT : library[n].game);
      Object.values(state).forEach((s) => { delete s.target; delete s.punishment; delete s.grudge; });
      picked = n; editor(); picker(); refresh();
    })), el("p", { class: "hint" }, library[picked]?.about || ""));
  }

  function spec() {
    return { players: game.players, strategies: game.strategies,
      outcomes: cellsOf(game).map((p) => ({ profile: nameOf(game, p), payoffs: game.payoffs[p[0]][p[1]] })) };
  }

  function fromLink() {
    if (location.hash.length < 2) return false;
    try {
      const g = JSON.parse(decodeURIComponent(location.hash.slice(1)));
      const [R, C] = g.strategies, name = (s) => typeof s === "string" && s.length <= 30;
      const good = g.players.length === 2 && g.strategies.length === 2 && [R, C].every((s) => s.length >= 1 && s.length <= MAX && s.every(name)) && g.players.every(name)
        && g.payoffs.length === R.length && g.payoffs.every((r) => r.length === C.length && r.every((c) => c.length === 2 && c.every((x) => typeof x === "number")));
      if (!good) throw new Error("bad shape");
      game = { players: g.players, strategies: g.strategies, payoffs: g.payoffs };
      if (Object.hasOwn(Panels, g.tab)) tab = g.tab;
      return true;
    } catch { $("status").textContent = "That link doesn't contain a valid game, so here is a price war."; return false; }
  }

  put($("files"), 
    el("button", { class: "button small", onclick: async (e) => {
      if (problem(game)) return;
      history.replaceState(null, "", link());
      try { await navigator.clipboard.writeText(location.href); e.target.textContent = "Copied"; } catch { e.target.textContent = "Copy it from the address bar"; }
      setTimeout(() => { e.target.textContent = "Copy link"; }, 1600);
    } }, "Copy link"),
    el("button", { class: "button small", onclick: () => {
      if (problem(game)) return;
      const url = URL.createObjectURL(new Blob([JSON.stringify(spec(), null, 1)], { type: "application/json" }));
      el("a", { href: url, download: "game.json" }).click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } }, "Download game.json"));

  if (!fromLink()) picked = "price_war";
  showPython();
  $("panel").append(el("p", { class: "hint" }, "Starting…"));
  tabs(); editor(); picker(); refresh();
  Py.call("library").then((l) => { library = l; picker(); }, () => {});
  addEventListener("hashchange", () => { if (location.hash !== link() && fromLink()) { picked = ""; tabs(); editor(); picker(); refresh(); } });
}
