/* Run boxes: <div class="hlw-run" data-title="..."><script type="text/plain">code</script></div>
   Each box runs every earlier box on the page silently, then prints its own output. print(...) writes a line. */
(function () {
  "use strict";
  function execute(blocks) { /* returns the last block's output */
    var out = [], live = false, print = function () { if (live) out.push(Array.prototype.slice.call(arguments).join(" ")); };
    var body = blocks.map(function (b, i) { return (i === blocks.length - 1 ? "__live();\n" : "") + b; }).join("\n;\n");
    new Function("print", "HLW", "__live", body)(print, typeof HLW === "undefined" ? undefined : HLW, function () { live = true; });
    return out.join("\n");
  }
  if (typeof module !== "undefined") { module.exports = execute; return; }
  var boxes = Array.prototype.slice.call(document.querySelectorAll(".hlw-run")), areas = [];
  boxes.forEach(function (box, n) {
    var src = box.querySelector("script").textContent.replace(/^\n+|\s+$/g, "");
    var head = document.createElement("div"), t = document.createElement("b"), run = document.createElement("button"), reset = document.createElement("button"), ta = document.createElement("textarea"), out = document.createElement("pre");
    head.className = "hlw-run-head"; t.textContent = box.getAttribute("data-title") || "Step " + (n + 1);
    run.type = reset.type = "button"; run.className = "btn primary"; reset.className = "btn"; run.textContent = "\u25b6 Run"; reset.textContent = "Reset";
    ta.value = src; ta.rows = src.split("\n").length + 1; ta.spellcheck = false; ta.setAttribute("aria-label", "Code: " + t.textContent); out.hidden = true; areas.push(ta);
    run.onclick = function () { out.hidden = false; out.classList.remove("bad"); try { out.textContent = execute(areas.slice(0, n + 1).map(function (a) { return a.value; })) || "(nothing printed)"; } catch (e) { out.textContent = String(e); out.classList.add("bad"); } };
    reset.onclick = function () { ta.value = src; out.hidden = true; };
    head.appendChild(t); head.appendChild(run); head.appendChild(reset); box.appendChild(head); box.appendChild(ta); box.appendChild(out);
  });
})();
