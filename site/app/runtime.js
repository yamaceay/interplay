// Shared by every interactive page: talking to Python, and small drawing helpers.
"use strict";

const ROOT = document.currentScript.src.replace(/app\/runtime\.js.*$/, "");

const Py = {
  worker: null, waiting: new Map(), next: 1, listeners: new Set(), state: "off", note: "",

  start() {
    if (this.worker) return;
    this.set("loading", "Loading Python…");
    this.worker = new Worker(ROOT + "app/worker.js", { type: "module" });
    this.worker.onmessage = ({ data }) => {
      if (data.status) this.set("loading", data.status);
      else if (data.ready) this.set("ready", "");
      else if (data.failed) this.set("failed", "Could not start Python: " + data.failed);
      else { this.waiting.get(data.id)?.(data.out); this.waiting.delete(data.id); }
    };
    this.worker.onerror = (e) => this.set("failed", "Could not start Python: " + (e.message || "worker error"));
  },
  stop() {                                   // the only way to interrupt running code
    this.worker?.terminate();
    this.worker = null;
    for (const done of this.waiting.values()) done({ error: "stopped", stopped: true });
    this.waiting.clear();
    this.set("off", "");
  },
  raw(fn, ...args) {
    this.start();
    const id = this.next++;
    return new Promise((done) => { this.waiting.set(id, done); this.worker.postMessage({ id, fn, args }); });
  },
  async call(fn, ...args) {
    const out = await this.raw(fn, ...args);
    if (out.error) throw new Error(out.error);
    return out.ok;
  },
  set(state, note) { this.state = state; this.note = note; this.listeners.forEach((f) => f(state, note)); },
  onState(f) { this.listeners.add(f); f(this.state, this.note); },
};

// Text always goes in as text nodes: names come from the visitor or a shared link.
function el(tag, attrs = {}, ...children) {
  const svg = ["svg", "g", "path", "line", "circle", "text", "polygon", "polyline", "title", "rect"].includes(tag);
  const node = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "value") node.value = v;
    else node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...solid(children));
  return node;
}
const solid = (children) => children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false);
const put = (node, ...children) => node.replaceChildren(...solid(children));

const num = (x, digits = 2) => String(+Number(x).toFixed(digits)).replace("-", "−");
const pct = (x) => (x > 0 && x < 0.005 ? "<1%" : x < 1 && x > 0.995 ? ">99%" : Math.round(100 * x) + "%");
const words = (s) => s.replaceAll("_", " ");

// Only the newest answer counts when a slider fires faster than Python replies.
function latest(work, show, fail) {
  let ticket = 0, busy = false, again = null;
  const go = async (...args) => {
    if (busy) { again = args; return; }
    busy = true;
    const mine = ++ticket;
    try { const r = await work(...args); if (mine === ticket && !again) show(r, ...args); }
    catch (e) { if (!again) fail(e); }
    busy = false;
    if (again) { const a = again; again = null; go(...a); }
  };
  return go;
}

function select(label, options, value, onchange) {
  const s = el("select", { onchange: () => onchange(s.value) },
    options.map(([v, t]) => el("option", { value: v }, t)));
  options.forEach(([v], i) => { s.options[i].value = v; });
  s.value = value;
  return el("label", { class: "field" }, el("span", {}, label), s);
}
