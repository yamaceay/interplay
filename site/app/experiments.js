"use strict";
{
  const CAFES = { players: ["Ada", "Ben"], strategies: [["Premium", "Discount"], ["Premium", "Discount"]], payoffs: [[[6, 6], [2, 7]], [[7, 2], [3, 3]]] };
  const GAMES = { cafes: "Price war (two cafés)", prisoners_dilemma: "Prisoner's Dilemma", chicken: "Chicken", stag_hunt: "Stag hunt", battle_of_sexes: "Opera or football", ultimatum: "Take it or leave it" };
  let library = null;

  async function gameCalled(name) {
    if (name === "cafes") return CAFES;
    library ??= await Py.call("library");
    return library[name].game;
  }

  function mount(id, panel, first, names) {
    const lab = document.querySelector(`#${id} .lab`), body = el("div"), state = {};
    const load = async (name) => {
      try { await Panels[panel].show(body, await gameCalled(name), state); } catch (e) { trouble(body)(e); }
    };
    body.append(el("p", { class: "hint" }, "Starting…"));
    lab.append(el("div", { class: "fields" }, select("Situation", names.map((n) => [n, GAMES[n]]), first, (n) => {
      delete state.target; delete state.punishment; load(n);
    })), body);
    return load(first);
  }

  // ------------------------------------------------- play a hidden opponent
  const NAMES = {
    grim_trigger: ["Grim trigger", "nice until betrayed once, then never again"], tit_for_tat: ["Tit-for-tat", "copies your last move"],
    win_stay_lose_shift: ["Win-stay, lose-shift", "cooperates after rounds in which you both did the same"],
    always_target: ["Always cooperates", "whatever you do"], always_punishment: ["Always defects", "whatever you do"] };

  function detective() {
    const lab = document.querySelector("#detective .lab"), g = { players: ["You", "Them"], strategies: [["Cooperate", "Defect"], ["Cooperate", "Defect"]], payoffs: [[[3, 3], [0, 5]], [[5, 0], [1, 1]]] };
    let truth, history, revealed, busy, r = null, advice = false;
    const T = [0, 0], P = [1, 1], box = el("div");
    const start = () => { const all = Object.keys(NAMES); truth = all[Math.floor(Math.random() * all.length)]; history = []; revealed = false; busy = false; return think(); };
    async function think() {
      try { r = await Py.call("advise", g, T, P, history, 0.9); render(); } catch (e) { trouble(box)(e); }
    }
    async function play(mine) {
      if (busy) return;
      busy = true;
      try {
        const theirs = await Py.call("opponent_move", g, truth, T, P, history);
        history.push([mine, theirs]);
        await think();
      } catch (e) { trouble(box)(e); }
      busy = false;
      box.querySelector(`[data-move="${mine}"]`)?.focus({ preventScroll: true });
    }
    function render() {
      const sum = (i) => history.reduce((t, [a, b]) => t + g.payoffs[a][b][i], 0), n = history.length;
      const mark = (x, who) => el("div", { class: `round ${who}${x ? " x" : ""}`, title: x ? "defected" : "cooperated" }, x ? "D" : "C");
      const sorted = Object.entries(r.beliefs), move = r.best_move;
      put(box, 
        el("div", { class: "row" },
          el("button", { class: "button", "data-move": 0, onclick: () => play(0) }, "Cooperate"),
          el("button", { class: "button", "data-move": 1, onclick: () => play(1) }, "Defect"),
          el("label", { class: "hint" }, el("input", { type: "checkbox", checked: advice, onchange: (e) => { advice = e.target.checked; render(); } }), " show me the best move")),
        advice && el("p", { class: "detail", role: "status" }, `Best now: ${move}${r.is_test ? ", as a test: you'll learn from their reaction" : ""}. (Worth ${num(r.value)} per round if you value the next round at 90% of this one.)`),
        n ? el("div", { class: "rounds", role: "img", "aria-label": `You: ${history.map(([a]) => "CD"[a]).join(" ")}. Them: ${history.map(([, b]) => "CD"[b]).join(" ")}.` },
          el("span", { class: "who" }, "You"), el("span", { class: "who" }, "Them"), history.map(([a, b]) => [mark(a, "a"), mark(b, "b")])) : el("p", { class: "hint" }, "Make your first move. You both choose at the same time."),
        n > 0 && el("p", { class: "verdict" }, `After ${n} round${n > 1 ? "s" : ""}: you ${sum(0)}, them ${sum(1)}. That's ${num(sum(0) / n)} per round for you.`),
        el("p", { class: "hint" }, "Who could it be? interplay's belief, allowing for 5% slips:"),
        bars(sorted.map(([k, p]) => [NAMES[k][0], p])),
        revealed && el("p", { class: "verdict" }, `It was: ${NAMES[truth][0]} (${NAMES[truth][1]}).`),
        el("div", { class: "row" },
          !revealed && el("button", { class: "button small", onclick: () => { revealed = true; render(); } }, "Reveal"),
          el("button", { class: "button small", onclick: start }, "New opponent")));
    }
    box.append(el("p", { class: "hint" }, "Starting…"));
    lab.append(box);
    return start();
  }

  showPython();
  const all = Object.keys(GAMES).filter((n) => n !== "ultimatum");
  // the anchor may point below sections that grow while loading
  Promise.allSettled([mount("kindness", "traits", "cafes", all), mount("fairness", "fairness", "ultimatum", ["ultimatum", "cafes", "prisoners_dilemma", "stag_hunt"]),
    Tree.mount(document.querySelector("#threats .lab")),
    mount("trust", "trust", "prisoners_dilemma", ["cafes", "prisoners_dilemma", "stag_hunt"]),
    mount("patience", "patience", "prisoners_dilemma", ["cafes", "prisoners_dilemma", "chicken"]), detective(), mount("split", "split", "chicken", ["cafes", "chicken", "battle_of_sexes", "prisoners_dilemma"])])
    .then(() => { if (location.hash && scrollY < 40) document.getElementById(location.hash.slice(1))?.scrollIntoView(); });
}
