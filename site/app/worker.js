// Runs the real interplay package in a background thread, so the page never freezes.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
let bridge = null;

async function text(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not fetch ${url} (${r.status})`);
  return r.text();
}

async function boot() {
  const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
  const py = await loadPyodide({ indexURL: PYODIDE });
  postMessage({ status: "Loading numpy and scipy…" });
  await py.loadPackage(["numpy", "scipy"], { messageCallback() {} });
  postMessage({ status: "Loading interplay…" });
  const names = JSON.parse(await text("../interplay/files.json"));
  const files = ["bridge.py", ...names.map((n) => "interplay/" + n)];
  const sources = await Promise.all(files.map((f) => text("../" + f)));
  py.FS.mkdirTree("interplay");
  files.forEach((f, i) => py.FS.writeFile(f, sources[i]));
  bridge = py.pyimport("bridge");
}

const ready = boot().then(() => postMessage({ ready: true }),
  (e) => { postMessage({ failed: e.message }); throw e; });

onmessage = async ({ data: { id, fn, args } }) => {
  try {
    await ready;
    const out = fn === "run" ? bridge.run(args[0], args[1]) : bridge[fn](...args.map((a) => JSON.stringify(a)));
    postMessage({ id, out: JSON.parse(out) });
  } catch (e) {
    postMessage({ id, out: { error: e.message } });
  }
};
