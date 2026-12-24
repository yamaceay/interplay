// Tutorial code cells: edit, run, reset. Running a cell first runs the ones above it.
"use strict";
{
  const cells = [...document.querySelectorAll(".cell")].map((root) => ({
    root, code: root.querySelector(".code"), run: root.querySelector(".run"), reset: root.querySelector(".reset"),
    state: root.querySelector(".state"), output: root.querySelector(".output"),
    original: root.querySelector(".code").value, recorded: root.querySelector(".output").textContent, ran: null,
  }));
  let running = false, fresh = true;

  const fit = (c) => { c.code.rows = c.code.value.split("\n").length; };
  const show = (c, text, failed) => {
    c.output.textContent = text;
    c.output.hidden = !text;
    c.output.classList.toggle("error", failed);
  };

  async function runTo(k) {
    if (running) { Py.stop(); return; }
    running = true;
    const first = cells.findIndex((c, i) => i <= k && c.ran !== c.code.value);
    const from = first < 0 ? k : first;
    cells[k].run.textContent = "Stop";
    for (let i = from; i <= k; i++) {
      const c = cells[i];
      c.state.textContent = Py.state === "ready" ? "Running…" : "Starting Python (a few seconds, only once)…";
      const source = c.code.value;
      const r = await Py.raw("run", source, fresh);
      fresh = false;
      if (r.error) {
        c.state.textContent = r.stopped ? "Stopped. Run again to restart Python." : r.error;
        cells.forEach((x) => { x.ran = null; });
        fresh = true;
        break;
      }
      show(c, r.output, r.failed);
      c.ran = r.failed ? null : source;
      c.state.textContent = r.failed ? "" : "Ran in your browser";
      if (r.failed) { if (i < k) cells[k].state.textContent = "An earlier cell failed: fix that one first."; break; }
    }
    // cells below may depend on what just changed
    cells.slice(k + 1).forEach((c) => { c.ran = null; });
    cells[k].run.textContent = "Run";
    running = false;
  }

  cells.forEach((c, k) => {
    fit(c);
    c.run.addEventListener("click", () => runTo(k));
    c.code.addEventListener("input", () => { fit(c); c.reset.hidden = c.code.value === c.original; });
    c.code.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); runTo(k); }
    });
    c.reset.addEventListener("click", () => {
      c.code.value = c.original; c.ran = null; fit(c); c.reset.hidden = true;
      show(c, c.recorded, false); c.state.textContent = "";
    });
  });
}
