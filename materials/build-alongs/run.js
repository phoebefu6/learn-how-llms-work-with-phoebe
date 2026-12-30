/* node run.js            writes bN.out.txt for every build-along
   node run.js check      also checks that each page carries the same code as bN.js */
const fs = require("fs"), path = require("path"), A = path.join(__dirname, "../../assets/");
globalThis.HLW = require(A + "hlw-live.js"); const execute = require(A + "hlw-run.js");
const split = s => s.split(/^\/\/== .*\n/m).slice(1).map(b => b.replace(/\s+$/, ""));
let bad = 0;
for (const f of fs.readdirSync(__dirname).filter(f => /^b\d\.js$/.test(f))) {
  const src = fs.readFileSync(path.join(__dirname, f), "utf8"), t = [...src.matchAll(/^\/\/== (.*)$/mg)].map(m => m[1]), b = split(src);
  fs.writeFileSync(path.join(__dirname, f.replace(".js", ".out.txt")), b.map((_, i) => "== " + t[i] + "\n" + execute(b.slice(0, i + 1))).join("\n\n") + "\n");
  if (process.argv[2] === "check") {
    const page = fs.readdirSync(path.join(__dirname, "../../courses")).find(p => p.startsWith(f.slice(0, 2) + "-")), h = fs.readFileSync(path.join(__dirname, "../../courses", page), "utf8");
    const got = [...h.matchAll(/<script type="text\/plain">([\s\S]*?)<\/script>/g)].map(m => m[1].trim());
    const ok = got.length === b.length && got.every((g, i) => g === b[i].trim()); if (!ok) bad++; console.log(page, got.length + "/" + b.length, ok ? "same code" : "DIFFERS");
  }
}
process.exit(bad ? 1 : 0);
