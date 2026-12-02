// Runs the code box with Pyodide (Python and numpy compiled to WebAssembly, on the reader's CPU); the page's
// helpers.py (in <script id="helpers">) draws into the canvas through showImage (pixels) or showPlot (curves).
const page = document.querySelector(".xp");
const code = page.querySelector("textarea");
const original = code.value;
const canvas = page.querySelector("canvas");
const state = page.querySelector(".state"), log = page.querySelector(".log"), go = page.querySelector(".go");
window.showImage = (bytes, w, h) => {
  const b = bytes.toJs(); bytes.destroy();
  last = null; canvas.style.aspectRatio = "";
  canvas.width = w; canvas.height = h;
  canvas.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(b.buffer, b.byteOffset, b.length), w, h), 0, 0);
};
let last = null;  // the last plot, redrawn in the other colours when the theme changes
window.showPlot = json => { last = JSON.parse(json); drawPlot(); };
function drawPlot() {
  if (!last) return;
  const css = getComputedStyle(document.body), color = name => css.getPropertyValue(name).trim();
  const w = canvas.clientWidth, panel = 0.62 * w, h = last.length * panel, dpr = devicePixelRatio || 1;
  canvas.style.aspectRatio = `${w} / ${h}`;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = color("--bg"); g.fillRect(0, 0, w, h);
  g.font = `12px ${css.fontFamily}`;
  const styles = { target: [color("--ink"), 1.2, [5, 4]], model: [color("--link"), 2.2, []], part: [color("--muted"), 1, []] };
  last.forEach((p, k) => {
    const xs = p.lines.flatMap(l => l.x), ys = p.lines.flatMap(l => l.y);
    const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
    let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
    const pad = 0.08 * (y1 - y0 || 1); y0 -= pad; y1 += pad;
    const left = 8, top = k * panel + 22, pw = w - 16, ph = panel - 34;
    const X = x => left + (x - x0) / (x1 - x0 || 1) * pw, Y = y => top + (y1 - y) / (y1 - y0) * ph;
    g.strokeStyle = color("--rule"); g.lineWidth = 1; g.setLineDash([]); g.strokeRect(left, top, pw, ph);
    if (y0 < 0 && y1 > 0) { g.beginPath(); g.moveTo(left, Y(0)); g.lineTo(left + pw, Y(0)); g.stroke(); }
    g.fillStyle = color("--muted"); g.fillText(p.title, left, top - 7);
    for (const l of p.lines) {
      if (l.style === "kink") {
        g.fillStyle = color("--link");
        l.x.forEach((x, i) => { g.beginPath(); g.arc(X(x), Y(l.y[i]), 3, 0, 2 * Math.PI); g.fill(); });
        continue;
      }
      const [c, lw, dash] = styles[l.style] || styles.model;
      g.strokeStyle = c; g.lineWidth = lw; g.setLineDash(dash); g.beginPath();
      l.x.forEach((x, i) => (i ? g.lineTo : g.moveTo).call(g, X(x), Y(l.y[i])));
      g.stroke();
    }
  });
}
document.getElementById("themebtn")?.addEventListener("click", () => setTimeout(drawPlot));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawPlot);
const print = s => { log.textContent += s + "\n"; };

let python = null;
async function boot() {
  state.textContent = "loading Python and numpy (about 10 MB, once)";
  const py = await loadPyodide();
  await py.loadPackage("numpy");
  py.FS.writeFile("/home/pyodide/helpers.py", document.getElementById("helpers").textContent);
  py.runPython("import sys; sys.path.insert(0, '/home/pyodide')");
  py.setStdout({ batched: print }); py.setStderr({ batched: print });
  return py;
}

async function run() {
  go.disabled = true; log.textContent = "";
  try {
    const py = await (python ??= boot());
    state.textContent = "running";
    py.runPython("import sys; sys.modules.pop('helpers', None)");  // a fresh helpers module for every run
    await new Promise(r => setTimeout(r, 30)); // let the status paint before Python blocks the page
    const start = performance.now(), scope = py.globals.get("dict")();
    try { py.runPython(code.value, { globals: scope }); } finally { scope.destroy(); }
    state.textContent = `done in ${((performance.now() - start) / 1000).toFixed(1)} s`;
  } catch (e) {
    state.textContent = "error"; print(String(e.message || e));
  } finally { go.disabled = false; }
}

go.addEventListener("click", run);
page.querySelector(".reset").addEventListener("click", () => { code.value = original; });
code.addEventListener("keydown", e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); } });
run();
