/* The look-back bench: a view over HLW (assets/hlw-live.js). <div class="hlw-bench" data-mode="full|explore">
   Page API for checks: HLW_BENCH.set({text, layer, head, row, col, mask, scale, positions, off}) and .state(). */
(function () {
  "use strict";
  var host = document.querySelector(".hlw-bench"); if (!host || !window.HLW) return;
  var H = window.HLW, full = host.getAttribute("data-mode") !== "explore", MAX = 26;
  var PRE = JSON.parse(host.getAttribute("data-presets") || "[]");
  var S = { text: PRE.length ? PRE[0][1] : "the claim is open.", layer: 0, head: 0, row: null, col: null, mask: true, scale: true, positions: true, off: [] }, R, base, pin = null;
  if (host.getAttribute("data-head")) { var a = host.getAttribute("data-head").split("."); S.layer = +a[0] - 1; S.head = +a[1] - 1; }
  function el(t, c, x) { var n = document.createElement(t); if (c) n.className = c; if (x != null) n.textContent = x; return n; }
  function btn(x, on, f, c) { var b = el("button", "btn" + (on ? " is-on" : "") + (c ? " " + c : ""), x); b.type = "button"; b.setAttribute("aria-pressed", on ? "true" : "false"); b.onclick = f; return b; }
  function row(label) { var r = el("div", "hlw-row"); r.appendChild(el("span", "hlw-k", label)); host.appendChild(r); return r; }
  function show(t) { return t.replace(/^ /, "\u00b7"); }
  function fx(v, n) { return v === -Infinity ? "blocked" : v.toFixed(n == null ? 3 : n); }
  function name() { return "layer " + (S.layer + 1) + ", head " + (S.head + 1); }
  function run() {
    var ids = H.encode(S.text).slice(0, MAX); if (ids.length < 2) ids = H.encode("the claim is open.");
    R = H.forward(ids, { mask: S.mask, scale: S.scale, positions: S.positions, off: S.off }); base = H.forward(ids);
    var T = ids.length; if (S.row == null || S.row >= T) S.row = T - 1; if (S.col == null || S.col >= T) S.col = null;
    if (S.col == null) { var A = R.layers[S.layer][S.head].att[S.row]; S.col = A.indexOf(Math.max.apply(null, A)); }
    draw();
  }
  function draw() {
    var keep = document.activeElement && document.activeElement.classList.contains("hlw-in");
    host.textContent = "";
    var T = R.ids.length, tok = R.ids.map(function (i) { return H.vocab[i]; }), hd = R.layers[S.layer][S.head], A = hd.att, r, i, t;
    host.appendChild(el("p", "hlw-rail", "Tiny model, real arithmetic; production models do the same maths at far larger size. " + H.meta.params.toLocaleString("en-US") + " trained numbers, " + H.cfg.layers + " layers of " + H.cfg.heads + " heads, trained on ten public-domain novels, so it knows Dickens and rivers and nothing about insurance."));
    if (PRE.length) { r = row("Start from"); PRE.forEach(function (p) { r.appendChild(btn(p[0], S.text === p[1], function () { S.text = p[1]; S.row = S.col = null; run(); })); }); }
    r = row("Your sentence"); var inp = el("input", "hlw-in"); inp.type = "text"; inp.value = S.text; inp.maxLength = 160; inp.setAttribute("aria-label", "Sentence to run through the model");
    inp.onchange = function () { S.text = inp.value; S.col = null; run(); }; r.appendChild(inp); r.appendChild(btn("Run", false, function () { S.text = inp.value; S.col = null; run(); }, "primary"));
    r = row("Head"); for (i = 0; i < H.cfg.layers; i++) for (t = 0; t < H.cfg.heads; t++) (function (l, h) { r.appendChild(btn("L" + (l + 1) + " \u00b7 H" + (h + 1), S.layer === l && S.head === h, function () { S.layer = l; S.head = h; S.col = null; run(); })); })(i, t);
    r = row("Switches");
    r.appendChild(btn("Causal mask: " + (S.mask ? "on" : "off"), !S.mask, function () { S.mask = !S.mask; run(); }));
    if (full) {
      r.appendChild(btn("Divide by \u221ad: " + (S.scale ? "on" : "off"), !S.scale, function () { S.scale = !S.scale; run(); }));
      r.appendChild(btn("Positions: " + (S.positions ? "on" : "off"), !S.positions, function () { S.positions = !S.positions; run(); }));
      var key = S.layer + "." + S.head, isOff = S.off.indexOf(key) >= 0;
      r.appendChild(btn((isOff ? "Restore L" : "Silence L") + (S.layer + 1) + " \u00b7 H" + (S.head + 1), isOff, function () { S.off = isOff ? S.off.filter(function (x) { return x !== key; }) : S.off.concat(key); run(); }));
      if (!S.mask || !S.scale || !S.positions || S.off.length) r.appendChild(btn("Reset switches", false, function () { S.mask = S.scale = S.positions = true; S.off = []; run(); }));
    }
    /* heatmap */
    var wrap = el("div", "hlw-heat"), g = el("div", "hlw-grid"); g.style.gridTemplateColumns = "minmax(4.6rem,auto) repeat(" + T + ", minmax(1.5rem, 2.6rem))";
    g.appendChild(el("span", "hlw-corner", "reads \u2192"));
    tok.forEach(function (x, u) { var c = el("span", "hlw-col" + (u === S.col ? " on" : "")); c.appendChild(el("i", null, show(x))); g.appendChild(c); });
    tok.forEach(function (x, q) {
      g.appendChild(el("span", "hlw-rowl" + (q === S.row ? " on" : ""), show(x)));
      tok.forEach(function (y, u) {
        var b = el("button", "hlw-cell" + (q === S.row && u === S.col ? " on" : "") + (S.mask && u > q ? " no" : "")); b.type = "button"; b.style.setProperty("--w", (S.mask && u > q ? 0 : A[q][u]).toFixed(4));
        b.title = show(x) + " reads " + show(y) + ": " + (S.mask && u > q ? "blocked by the mask" : A[q][u].toFixed(3)); b.setAttribute("aria-label", b.title);
        b.onclick = function () { S.row = q; S.col = u; draw(); }; g.appendChild(b);
      });
    });
    wrap.appendChild(g); host.appendChild(wrap);
    /* row bars */
    var W = A[S.row], samePin = pin && pin.att[0][0].length === T, P = samePin ? pin.att[S.layer][S.head][S.row] : null;
    host.appendChild(el("p", "hlw-note", "Row \u201c" + show(tok[S.row]) + "\u201d in " + name() + ": where this token looks. The bars add up to 1." + (P ? " Pink outline = the pinned run." : "")));
    var bars = el("div", "hlw-bars");
    W.map(function (w, u) { return [w, u]; }).filter(function (x) { return !S.mask || x[1] <= S.row; }).sort(function (a, b) { return b[0] - a[0] || a[1] - b[1]; }).slice(0, 6).forEach(function (x) {
      var b = el("div", "hlw-bar"); b.appendChild(el("span", "hlw-bl", show(tok[x[1]]) + "  #" + (x[1] + 1))); var tr = el("span", "hlw-tr"), f = el("i"); f.style.width = (x[0] * 100).toFixed(1) + "%"; tr.appendChild(f);
      if (P) { var o = el("em"); o.style.width = (P[x[1]] * 100).toFixed(1) + "%"; tr.appendChild(o); }
      b.appendChild(tr); b.appendChild(el("b", null, x[0].toFixed(3) + (P ? " (was " + P[x[1]].toFixed(3) + ")" : ""))); bars.appendChild(b);
    }); host.appendChild(bars);
    r = row("Compare"); r.appendChild(btn(pin ? "Pin this run instead" : "Pin this run, then change a word", false, function () { pin = { text: S.text, att: R.layers.map(function (l) { return l.map(function (h) { return h.att; }); }) }; draw(); }));
    if (pin) { r.appendChild(btn("Unpin", false, function () { pin = null; draw(); })); r.appendChild(el("span", "hlw-note", samePin ? "Pinned: \u201c" + pin.text + "\u201d" : "Pinned run has a different number of tokens, so cells do not line up.")); }
    if (full) arithmetic(tok, hd);
    /* read-outs */
    var rd = el("div", "hlw-read"), top = H.top(R.probs[T - 1], 5);
    function num(v, l) { var n = el("div", "hlw-num"); n.appendChild(el("b", null, v)); n.appendChild(el("span", null, l)); rd.appendChild(n); }
    num(R.mean.toFixed(3), "average surprise on this sentence, in nats (lower is better)");
    if (full) num((R.mean - base.mean >= 0 ? "+" : "") + (R.mean - base.mean).toFixed(3), "change against the untouched model");
    num(show(top[0].token) + " " + (top[0].p * 100).toFixed(1) + "%", "its top guess for the next token");
    host.appendChild(rd);
    host.appendChild(el("p", "hlw-note", "Next five guesses: " + top.map(function (x) { return show(x.token) + " " + (x.p * 100).toFixed(1) + "%"; }).join("  |  ") + ". A dot marks a leading space."));
    if (full) { var d = R.mean - base.mean, v = null;
      if (!S.mask) v = ["bad", "Mask off: tokens now read words that come after them. In use those words do not exist yet, so this reading is not one the model could make, and it was never trained this way."];
      else if (S.off.length || !S.scale || !S.positions) v = d > 0 ? ["bad", "Worse by " + d.toFixed(3) + " nats: the part you switched was doing work on this sentence."] : ["good", "Not worse on this sentence (" + d.toFixed(3) + "). One sentence is one sample; try another before calling the part useless."];
      if (v) host.appendChild(el("p", "hlw-verdict " + v[0], v[1])); }
    if (full) {
      r = row("Fair test"); var res = el("span", "hlw-note", "One sentence is one sample. Score the same switches on 40 passages the model never saw.");
      r.appendChild(btn("Score 40 held-out passages", false, function () { res.textContent = "Reading 2,560 tokens..."; setTimeout(function () { var x = fair(); res.textContent = "Average surprise " + x.now.toFixed(3) + " nats; untouched " + x.base.toFixed(3) + "; change " + (x.now - x.base >= 0 ? "+" : "") + (x.now - x.base).toFixed(3) + "."; }, 30); }, "hlw-fair")); r.appendChild(res);
    }
    if (keep) { var n = host.querySelector(".hlw-in"); n.focus(); }
  }
  var fairBase = null;
  function fair() { if (fairBase == null) fairBase = H.heldout({}); return { base: fairBase, now: H.heldout({ mask: S.mask, scale: S.scale, positions: S.positions, off: S.off }) }; }
  function arithmetic(tok, hd) {
    var q = hd.q[S.row], k = hd.k[S.col], raw = H.dot(q, k), s = hd.score[S.row][S.col], w = hd.att[S.row][S.col], box = el("div", "hlw-math"), sq = Math.sqrt(q.length);
    box.appendChild(el("b", null, "The arithmetic behind one cell: \u201c" + show(tok[S.row]) + "\u201d reads \u201c" + show(tok[S.col]) + "\u201d"));
    var lines = ["q  = [" + q.map(function (v) { return v.toFixed(2); }).join(", ") + "]", "k  = [" + k.map(function (v) { return v.toFixed(2); }).join(", ") + "]", "q \u00b7 k = " + raw.toFixed(4)];
    if (s === -Infinity) lines.push("the mask replaces the score with minus infinity", "softmax turns that into exactly 0");
    else { var live = hd.score[S.row].filter(function (v) { return v !== -Infinity; }), Z = live.reduce(function (a, v) { return a + Math.exp(v); }, 0);
      lines.push(S.scale ? "divide by \u221a" + q.length + " = " + sq + "  ->  " + s.toFixed(4) : "no division by \u221a" + q.length + "  ->  " + s.toFixed(4), "e^" + s.toFixed(4) + " / (sum over " + live.length + " readable tokens) = " + Math.exp(s).toFixed(4) + " / " + Z.toFixed(4) + " = " + w.toFixed(4)); }
    var pre = el("pre", null, lines.join("\n")); box.appendChild(pre); host.appendChild(box);
  }
  window.HLW_BENCH = { fair: fair, set: function (o) { Object.keys(o).forEach(function (k) { S[k] = o[k]; }); if (o.text !== undefined && o.row === undefined) S.row = null; if (o.col === undefined) S.col = null; run(); return window.HLW_BENCH.state(); },
    state: function () { return { tokens: H.vocab && R.ids.map(function (i) { return H.vocab[i]; }), row: S.row, col: S.col, weight: R.layers[S.layer][S.head].att[S.row][S.col], mean: R.mean, base: base.mean, top: H.top(R.probs[R.ids.length - 1], 3) }; } };
  run();
})();
