/* How LLMs Work - the engine and the look-back bench.
   Every number is computed here, live, from assets/hlw-weights.js. materials/hlw_reference.py runs the same
   arithmetic in numpy from the same file; materials/compare-canon.js checks the two agree. */
(function (root) {
  "use strict";
  var W = root.HLW_WEIGHTS || (typeof require !== "undefined" ? require("./hlw-weights.js") : null);
  if (!W) return;
  var C = W.cfg, dh = C.d / C.heads, V = W.vocab, ID = {}, RANK = {}, M = {}, cache = {};
  V.forEach(function (t, i) { ID[t] = i; });
  W.merges.forEach(function (m, i) { RANK[m[0] + "\u0000" + m[1]] = i; });

  function bytes(b64) {
    if (typeof Buffer !== "undefined") { var b = Buffer.from(b64, "base64"); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); }
    var s = atob(b64), u = new Uint8Array(s.length); for (var i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return u.buffer;
  }
  Object.keys(W.weights).forEach(function (k) {
    var a = W.weights[k];
    if (a.f) { M[k] = Float64Array.from(new Float32Array(bytes(a.f))); return; }
    var q = new Int8Array(bytes(a.q)), s = new Float32Array(bytes(a.s)), n = a.shape[1];
    M[k] = Array.from(s, function (sc, r) { var o = new Float64Array(n); for (var c = 0; c < n; c++) o[c] = q[r * n + c] * sc; return o; });
  });

  /* ---- tokenizer: the same merges, in the same order, as training ---- */
  function normalise(s) {
    s = s.toLowerCase().replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"').replace(/\u2014/g, " - ").replace(/\u2013/g, "-").replace(/--/g, " - ").replace(/_/g, "").replace(/\s+/g, " ");
    return s.split("").filter(function (c) { return W.keep.indexOf(c) >= 0; }).join("").replace(/ +/g, " ").trim();
  }
  function word(w) {
    if (cache[w]) return cache[w];
    var s = w.split("");
    while (s.length > 1) {
      var best = Infinity, at = -1, i;
      for (i = 0; i + 1 < s.length; i++) { var r = RANK[s[i] + "\u0000" + s[i + 1]]; if (r !== undefined && r < best) { best = r; at = i; } }
      if (at < 0) break;
      var a = s[at], b = s[at + 1], o = [];
      for (i = 0; i < s.length; i++) { if (i + 1 < s.length && s[i] === a && s[i + 1] === b) { o.push(a + b); i++; } else o.push(s[i]); }
      s = o;
    }
    return (cache[w] = s.map(function (x) { return ID[x]; }));
  }
  function encode(text) {
    var out = []; ((" " + normalise(text)).match(/ ?[a-z]+| ?[0-9]+| ?[^ a-z0-9]/g) || []).forEach(function (w) { out = out.concat(word(w)); });
    return out;
  }
  function decode(ids) { return ids.map(function (i) { return V[i]; }).join(""); }

  /* ---- the forward pass ---- */
  function dot(a, b) { var s = 0; for (var i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  function matvec(A, x) { return A.map(function (r) { return dot(r, x); }); }
  function softmax(z) { var m = Math.max.apply(null, z), e = z.map(function (v) { return Math.exp(v - m); }), s = e.reduce(function (a, b) { return a + b; }, 0); return e.map(function (v) { return v / s; }); }
  function layernorm(x, n) {
    var g = M[n + ".weight"], b = M[n + ".bias"], N = x.length, mu = 0, v = 0, i;
    for (i = 0; i < N; i++) mu += x[i]; mu /= N;
    for (i = 0; i < N; i++) v += (x[i] - mu) * (x[i] - mu); v = Math.sqrt(v / N + 1e-5);
    var o = new Array(N); for (i = 0; i < N; i++) o[i] = (x[i] - mu) / v * g[i] + b[i]; return o;
  }
  function add(a, b) { return a.map(function (v, i) { return v + b[i]; }); }

  /* opt: mask, scale, positions (all default true), off: ["0.1"] = layer 0, head 1 (both counted from 0) */
  function forward(ids, opt) {
    opt = opt || {}; ids = ids.slice(0, C.ctx);
    var mask = opt.mask !== false, scale = opt.scale !== false, pos = opt.positions !== false, off = opt.off || [];
    var T = ids.length, X = ids.map(function (id, t) { return pos ? add(Array.from(M["tok.weight"][id]), M["pos.weight"][t]) : Array.from(M["tok.weight"][id]); });
    var layers = [], h, t, u, i;
    for (var l = 0; l < C.layers; l++) {
      var p = "blocks." + l + ".", N = X.map(function (x) { return layernorm(x, p + "ln1"); });
      var Q = N.map(function (n) { return matvec(M[p + "q.weight"], n); }), K = N.map(function (n) { return matvec(M[p + "k.weight"], n); }), Vv = N.map(function (n) { return matvec(M[p + "v.weight"], n); });
      var Z = X.map(function () { return new Array(C.d).fill(0); }), heads = [];
      for (h = 0; h < C.heads; h++) {
        var part = function (r) { return r.slice(h * dh, (h + 1) * dh); }, q = Q.map(part), k = K.map(part), v = Vv.map(part), S = [], A = [];
        for (t = 0; t < T; t++) {
          var row = []; for (u = 0; u < T; u++) row.push(mask && u > t ? -Infinity : dot(q[t], k[u]) / (scale ? Math.sqrt(dh) : 1));
          S.push(row); A.push(softmax(row));
          if (off.indexOf(l + "." + h) < 0) for (u = 0; u < T; u++) for (i = 0; i < dh; i++) Z[t][h * dh + i] += A[t][u] * v[u][i];
        }
        heads.push({ q: q, k: k, v: v, score: S, att: A });
      }
      X = X.map(function (x, t) {
        x = add(x, matvec(M[p + "o.weight"], Z[t]));
        var m = add(matvec(M[p + "up.weight"], layernorm(x, p + "ln2")), M[p + "up.bias"]).map(function (z) { return z > 0 ? z : 0; });
        return add(x, add(matvec(M[p + "down.weight"], m), M[p + "down.bias"]));
      });
      layers.push(heads);
    }
    var logits = X.map(function (x) { return matvec(M["tok.weight"], layernorm(x, "ln")); }), probs = logits.map(softmax), loss = [];
    for (t = 0; t + 1 < T; t++) loss.push(-Math.log(probs[t][ids[t + 1]]));
    return { ids: ids, layers: layers, logits: logits, probs: probs, loss: loss, mean: loss.length ? loss.reduce(function (a, b) { return a + b; }, 0) / loss.length : null };
  }
  /* the same switches, scored on forty passages the model never trained on */
  function heldout(opt) { var s = 0; W.heldout.forEach(function (w) { s += forward(w, opt).mean; }); return s / W.heldout.length; }
  function top(p, n) { return p.map(function (v, i) { return [v, i]; }).sort(function (a, b) { return b[0] - a[0] || a[1] - b[1]; }).slice(0, n).map(function (x) { return { token: V[x[1]], id: x[1], p: x[0] }; }); }
  function cosine(a, b) { return dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b)); }
  function near(w, n) {
    var ids = encode(w); if (ids.length !== 1) return null; var e = M["tok.weight"];
    return e.map(function (r, i) { return [cosine(e[ids[0]], r), i]; }).filter(function (x) { return x[1] !== ids[0]; }).sort(function (a, b) { return b[0] - a[0]; }).slice(0, n).map(function (x) { return { token: V[x[1]], cos: x[0] }; });
  }
  var API = { cfg: C, meta: W.meta, vocab: V, merges: W.merges, weights: M, normalise: normalise, encode: encode, decode: decode, forward: forward, heldout: heldout, passages: W.heldout, softmax: softmax, layernorm: layernorm, top: top, near: near, cosine: cosine, dot: dot };
  root.HLW = API; if (typeof module !== "undefined") module.exports = API;
})(typeof window !== "undefined" ? window : globalThis);
