#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const htmlPath = path.resolve(__dirname, "..", "index.html");
const html = fs.readFileSync(htmlPath, "utf8");

const m = html.match(/<script>\s*([\s\S]*?)<\/script>\s*<\/body>/);
if (!m) {
  console.error("ERROR: Could not locate inline application <script> block in index.html");
  process.exit(1);
}

const rawJs = m[1];
const exposedJs = rawJs.replace(
  /initUI\(\);\s*\}\)\(\);/,
  "globalThis.__EXPORTS = { PRESETS, state, solveAnalytical, runGroupGanttDES, runClosedLoopDES, buildMarkdownReport }; })();"
);

const els = {};
const mkEl = (id) => {
  if (!els[id]) {
    els[id] = {
      id,
      innerHTML: "",
      textContent: "",
      value: "",
      className: "",
      style: {},
      classList: { toggle() {}, add() {}, remove() {} },
      addEventListener() {},
      querySelectorAll() { return []; },
      getAttribute() { return ""; },
      setAttribute() {},
      getBoundingClientRect() { return { width: 100, height: 50 }; }
    };
  }
  return els[id];
};

function makeSandbox() {
  return {
    console, Math, Date, String, Number, Array, Object, Boolean, parseFloat, isNaN,
    document: {
      documentElement: { setAttribute() {}, getAttribute() { return ""; } },
      getElementById: mkEl,
      querySelectorAll: () => [],
      createElement: () => mkEl("tmp"),
      body: { appendChild() {}, removeChild() {} }
    },
    window: {
      addEventListener() {},
      matchMedia: () => ({ matches: false }),
      innerWidth: 1440,
      innerHeight: 900
    },
    URL: { createObjectURL: () => "blob:test", revokeObjectURL() {} },
    Blob: class Blob { constructor(a) { this.a = a; } },
    setTimeout: () => {}
  };
}

const sb = makeSandbox();
vm.createContext(sb);
vm.runInContext(exposedJs, sb);

const { PRESETS, solveAnalytical, runGroupGanttDES, runClosedLoopDES, buildMarkdownReport } = sb.__EXPORTS;
let failures = 0;

console.log("=== 1. Preset Analytical / DES Parity & Physical Conservation ===");
for (const pr of PRESETS) {
  const p = {
    ...pr.params,
    jitter_cv: 0,
    delta_skew: 0,
    fgMode: "v12",
    simMode: "deterministic",
    shockEnabled: true,
    seed: 20261227
  };
  const an = solveAnalytical(p);
  const g = runGroupGanttDES(p, an);
  const cl = runClosedLoopDES(p, an);
  const parityErr = Math.abs(g.dynEnd - an.T_group_dyn);
  const statParityErr = Math.abs(g.statEnd - an.T_group_static_cur);
  const infoLB = (p.D_prio + p.D_bg) / an.B_m;

  console.log(
    `${pr.id.padEnd(16)} | a*=${an.alpha_star.toFixed(4)} | dyn=${an.T_total_dyn.toFixed(1)}us ` +
    `| stat*=${an.staticAtStar.total.toFixed(1)}us | infoLB=${infoLB.toFixed(1)}us ` +
    `| vs a*=${an.speedup_vs_star >= 0 ? "+" : ""}${an.speedup_vs_star.toFixed(1)}% ` +
    `| DESerr=${parityErr.toFixed(4)}us | zone=${an.zone}`
  );

  if (parityErr > 0.01 || statParityErr > 0.01) {
    console.error(`  FAIL: DES parity mismatch on ${pr.id}: dyn=${parityErr}, stat=${statParityErr}`);
    failures++;
  }
  if (an.staticAtStar.total + 1e-4 < infoLB || an.T_total_dyn + 1e-4 < infoLB) {
    console.error(`  FAIL: Bandwidth conservation lower bound violated on ${pr.id}`);
    failures++;
  }
  const md = buildMarkdownReport(p, an, g, cl);
  if (md.includes("NaN") || md.includes("undefined")) {
    console.error(`  FAIL: Markdown export contains NaN/undefined on ${pr.id}`);
    failures++;
  }
}

console.log("\n=== 2. Full UI Initialization & SVG Render Dry-Run ===");
const sb2 = makeSandbox();
vm.createContext(sb2);
vm.runInContext(rawJs, sb2);

const requiredPanels = [
  "kpi-grid", "gantt-svg-wrap", "alpha-svg-wrap", "alpha-matrix-body",
  "slope-svg-wrap", "nc-svg-wrap", "ep-infl-svg-wrap", "ep-tput-svg-wrap",
  "cl-guard-svg-wrap", "cl-lat-svg-wrap"
];
for (const id of requiredPanels) {
  const out = els[id]?.innerHTML || "";
  if (out.length < 50 || out.includes("NaN") || out.includes("undefined")) {
    console.error(`  FAIL: Panel #${id} rendered invalid content (len=${out.length})`);
    failures++;
  } else {
    console.log(`  OK   #${id.padEnd(18)} (${out.length} bytes)`);
  }
}

if (failures > 0) {
  console.error(`\nFAILED with ${failures} error(s).`);
  process.exit(1);
}
console.log("\nPASS: All presets obey bandwidth conservation, 0.0000 us DES parity, and clean SVG rendering.");
