/* node compare-canon.js <full.json> [--plant]
   Compares the page engine with the numpy reference BY VALUE, tolerance 1e-6. --plant shifts one attention weight by 0.1 percent and must fail. */
const fs = require("fs"), HLW = require("../assets/hlw-live.js"), full = JSON.parse(fs.readFileSync(process.argv[2], "utf8")), TOL = 1e-6;
const opt = n => { if (n === "mask off") return { mask: false }; if (n === "no positions") return { positions: false }; if (n === "no division by sqrt(d)") return { scale: false };
  if (n === "silence all eight heads") return { off: [0, 1].flatMap(l => [0, 1, 2, 3].map(h => l + "." + h)) }; const m = n.match(/L(\d) H(\d)/); return m ? { off: [(m[1] - 1) + "." + (m[2] - 1)] } : {}; };
if (process.argv.includes("--plant")) { const a = full[0].att; const i = a.findIndex(v => v > .1 && v < .9); a[i] *= 1.001; }
let n = 0, bad = 0, worst = 0;
const check = (a, b, what) => { n++; const d = Math.abs(a - b); worst = Math.max(worst, d); if (!(d <= TOL)) { bad++; if (bad < 6) console.log("DIFFERS", what, a, b); } };
for (const c of full) {
  if (c.ladder) { c.ladder.forEach(([k, v]) => check(HLW.heldout(opt(k)), v, "ladder " + k)); continue; }
  const ids = HLW.encode(c.text); if (JSON.stringify(ids) !== JSON.stringify(c.ids)) { bad++; console.log("TOKENS DIFFER", c.text); continue; }
  const o = HLW.forward(ids, opt(c.rung)), T = ids.length; let i = 0;
  for (const l of o.layers) for (const h of l) for (let t = 0; t < T; t++) for (let u = 0; u < T; u++) check(h.att[t][u], c.att[i++], c.text + " | " + c.rung);
  o.logits[T - 1].forEach((v, j) => check(v, c.last[j], "logit")); o.loss.forEach((v, j) => check(v, c.loss[j], "loss"));
}
console.log(n, "values compared, largest gap", worst.toExponential(2), bad ? bad + " FAILED" : "all agree to 1e-6"); process.exit(bad ? 1 : 0);
