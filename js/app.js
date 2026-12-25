(function () {
  "use strict";
  const D = window.DD, $ = U.$, esc = U.esc, pct = v => (v * 100).toFixed(v > 0 && v < 0.1 ? 1 : 0) + "%", num = v => Math.round(v).toLocaleString("en");
  const LABEL = Object.assign({ normal: "Normal" }, Object.fromEntries(Object.entries(D.ATTACKS).map(([k, v]) => [k, v.label])));
  let model, val, test, th, thB, seed = 1, own = false, results = null, busy = null;

  function train(rows, done) {
    if (busy) busy.terminate(); const w = busy = new Worker("js/worker.js"); $("#again").disabled = true;
    w.onmessage = e => { if (e.data.progress) { $("#state").textContent = `Training on ${num(rows.length)} normal events… ${Math.round(e.data.progress * 100)}%`; return; } w.terminate(); busy = null; $("#again").disabled = false; model = e.data.model; done(e.data.ms); };
    w.onerror = () => { $("#again").disabled = false; $("#state").textContent = "Training couldn't start in this browser. Try a current version of Chrome, Edge, Firefox or Safari."; };
    w.postMessage({ rows, seed });
  }
  function demo() {
    own = false; results = null; $("#save").hidden = true; const rows = D.dataset(seed * 10 + 1, 5000, 0).map(r => r.x);
    val = D.dataset(seed * 10 + 2, 2000, 0); test = D.dataset(seed * 10 + 3, 2000, 100);
    train(rows, ms => { $("#state").textContent = `Trained on ${num(rows.length)} normal events in ${(ms / 1000).toFixed(1)} seconds, then tested on ${num(test.length)} new ones.`; [val, test].forEach(s => s.forEach(r => { r.r = D.score(model, r.x); r.b = D.baseline(model.scaler, r.x); })); render(); setEvent(test.find(r => r.kind === "slow").x); });
  }
  function render() {
    const far = +$("#far").value / 100; $("#farV").textContent = `about ${pct(far)} of normal events`;
    th = D.quantile(val.map(r => r.r.score), 1 - far); thB = D.quantile(val.map(r => r.b), 1 - far);
    const e = D.evaluate(test, r => r.r.score, th), b = D.evaluate(test, r => r.b, thB), neg = test.filter(r => r.kind === "normal").map(r => r.r.score), pos = test.filter(r => r.kind !== "normal").map(r => r.r.score);
    $("#facts").innerHTML = `<div><span>Attacks caught</span><b>${e.tp} of ${e.attacks}</b></div><div><span>False alarms</span><b>${e.fp}</b><span>in ${num(neg.length)} normal events</span></div><div><span>Alerts that were real</span><b>${pct(e.precision)}</b></div><div><span>Ranking score (AUC)</span><b>${D.auc(neg, pos).toFixed(3)}</b><span>1 is perfect, 0.5 is guessing</span></div>`;
    $("#cmp").innerHTML = Object.keys(D.ATTACKS).map(k => `<tr><td>${D.ATTACKS[k].label}<br><span class="mute">${D.ATTACKS[k].hint}</span></td><td class="n">${e.by[k].hit} of ${e.by[k].n}</td><td class="n">${b.by[k].hit} of ${b.by[k].n}</td></tr>`).join("");
    hist(neg, pos);
    const fl = test.filter(r => r.r.score > th).sort((x, y) => y.r.score - x.r.score), show = pickMix(fl);
    $("#flag").innerHTML = show.map((r, i) => `<tr data-i="${i}"><td><button style="min-height:0;padding:2px 8px">${LABEL[r.kind]}</button>${r.kind === "normal" ? ' <span class="mute">false alarm</span>' : ""}</td><td class="n">${r.r.score.toFixed(2)}</td><td>${reason(r.r)}</td>${r.x.map((v, j) => `<td class="n">${j === 0 ? v.toFixed(1) : num(v)}</td>`).join("")}</tr>`).join("");
    $("#flag").onclick = ev => { const t = ev.target.closest("[data-i]"); if (t) { setEvent(show[+t.dataset.i].x); $("#hT").scrollIntoView({ block: "start" }); } };
    if (model && ev) verdict();
  }
  /* Up to 6 of each kind, so one attack type does not fill the list. */
  const pickMix = a => { const c = {}; return a.filter(r => (c[r.kind] = (c[r.kind] || 0) + 1) <= 6); };
  const reason = r => { const i = r.share.indexOf(Math.max(...r.share)); return `${D.FEATURES[i]}, ${Math.round(r.share[i] * 100)}%`; };
  function hist(neg, pos) {
    const W = 640, H = 230, T = 24, L = 38, B = 38, lg = v => Math.log10(Math.max(v, 1e-4)), lo = -4, hi = Math.ceil(Math.max(...pos.concat(neg).map(lg))), n = 44, bin = a => { const c = Array(n).fill(0); a.forEach(v => { c[Math.min(n - 1, Math.floor((lg(v) - lo) / (hi - lo) * n))]++; }); return c.map(v => v / a.length); };
    const N = bin(neg), P = bin(pos), top = Math.max(...N, ...P), x = v => L + (v - lo) / (hi - lo) * (W - L), y = v => H - B - v / top * (H - B - T), bw = (W - L) / n;
    const bars = (a, c, who) => a.map((v, i) => v ? `<rect x="${(L + i * bw + 1).toFixed(1)}" y="${y(v).toFixed(1)}" width="${(bw - 2).toFixed(1)}" height="${(H - B - y(v)).toFixed(1)}" fill="var(${c})" fill-opacity=".85" data-tip="${pct(v)} of ${who} events score ${fmt(10 ** (lo + i * (hi - lo) / n))} to ${fmt(10 ** (lo + (i + 1) * (hi - lo) / n))}"/>` : "").join("");
    const tx = x(lg(th)); let ax = ""; for (let v = lo; v <= hi; v++) ax += `<text x="${x(v)}" y="${H - B + 16}" text-anchor="middle">${10 ** v < 1 ? +(10 ** v).toFixed(4) : num(10 ** v)}</text>`;
    $("#hist").innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Drift scores. Normal events sit left of the cut-off, attacks to the right."><line x1="${L}" x2="${W}" y1="${H - B}" y2="${H - B}" stroke="var(--line)"/>${bars(N, "--one", "normal")}${bars(P, "--two", "attack")}<line x1="${tx}" x2="${tx}" y1="${T - 6}" y2="${H - B}" stroke="var(--ink)" stroke-width="2" stroke-dasharray="5 4"/><text x="${tx}" y="12" text-anchor="middle" style="fill:var(--ink)">Cut-off ${fmt(th)}</text>${ax}<text x="${(W + L) / 2}" y="${H - 4}" text-anchor="middle">Drift score (each step is 10 times larger)</text><text x="0" y="${y(top) + 4}">${pct(top)}</text></svg>`;
  }
  const fmt = v => v >= 10 ? v.toFixed(0) : v >= 0.1 ? v.toFixed(2) : v.toPrecision(1);

  /* ---------- try an event ---------- */
  let ev = null; const S = [[0, 8, .1], [0, 100, 1], [0, 13, .05], [0, 40, 1]];
  $("#sliders").innerHTML = D.FEATURES.map((f, i) => `<label><span>${f}: <b id="v${i}" style="color:var(--ink)"></b></span><input type="range" id="s${i}" min="${S[i][0]}" max="${S[i][1]}" step="${S[i][2]}"></label>`).join("") + `<p class="mute">Entropy is how random file contents look, from 0 to 8. Encrypted files are close to 8.</p>`;
  $("#presets").innerHTML = `<button data-k="normal">Normal</button>` + Object.keys(D.ATTACKS).map(k => `<button data-k="${k}">${D.ATTACKS[k].label}</button>`).join("");
  const R = D.rng(77); $("#presets").onclick = e => { const k = e.target.dataset.k; if (k) setEvent(k === "normal" ? D.normal(R) : D.ATTACKS[k].make(R)); };
  D.FEATURES.forEach((_, i) => { $("#s" + i).oninput = () => { ev[i] = i === 2 ? Math.expm1(+$("#s2").value) : +$("#s" + i).value; verdict(); }; });
  function setEvent(x) { ev = x.slice(); D.FEATURES.forEach((_, i) => { $("#s" + i).value = i === 2 ? Math.log1p(x[2]) : x[i]; }); verdict(); }
  function verdict() {
    if (!model) return; const r = D.score(model, ev), bad = r.score > th, top = r.share.indexOf(Math.max(...r.share)), show = (i, v) => i === 0 ? v.toFixed(1) : num(v);
    D.FEATURES.forEach((_, i) => { $("#v" + i).textContent = show(i, ev[i]); $("#s" + i).setAttribute("aria-valuetext", show(i, ev[i])); });
    $("#verdict").innerHTML = `<h3 class="${bad ? "bad" : "good"}" style="font-size:1.3rem">${bad ? "Flagged as unusual" : "Looks normal"}</h3><p>Drift ${fmt(r.score)}, cut-off ${fmt(th)}. ${bad ? `The biggest mismatch is <b>${D.FEATURES[top]}</b>: given the other signals, the network expected about ${show(top, r.expected[top])} and saw ${show(top, ev[top])}.` : "The network could rebuild this event from what it learned."}</p><div><h3>Share of the mismatch</h3>${D.FEATURES.map((f, i) => `<div class="hbar"><span>${f}</span><span><i style="width:${(r.share[i] * 100).toFixed(1)}%"></i></span><b>${Math.round(r.share[i] * 100)}%</b></div>`).join("")}</div>${D.baseline(model.scaler, ev) <= thB && bad ? `<p class="note">No single value here is extreme, so the simple rule misses it. Only the combination is odd.</p>` : ""}`;
  }

  /* ---------- own data ---------- */
  const NAMES = [["entropy", "file_entropy", "file entropy"], ["cpu", "process_cpu", "cpu %", "cpu_percent"], ["net", "network_bytes", "network kb", "network"], ["logins", "login_count"]];
  async function rowsOf(file) { const o = window.CSV.parse(await file.text()); return o.map(r => NAMES.map(n => { const v = window.CSV.pick(r, n); return v === "" ? NaN : Number(v); })).filter(x => x.every(v => isFinite(v) && v >= 0)); }
  $("#fNorm").onchange = async e => {
    const f = e.target.files[0]; if (!f) return; const rows = await rowsOf(f);
    if (rows.length < 200) { $("#own").textContent = `Found ${rows.length} usable rows. At least 200 are needed, with the columns entropy, cpu, net and logins.`; return; }
    const hold = rows.filter((_, i) => i % 5 === 0), tr = rows.filter((_, i) => i % 5); $("#own").textContent = "Training on your file…";
    train(tr, () => { own = true; val = hold.map(x => ({ x, kind: "normal", r: D.score(model, x), b: D.baseline(model.scaler, x) })); test = D.dataset(seed * 10 + 3, 0, 0); th = D.quantile(val.map(r => r.r.score), .99); thB = D.quantile(val.map(r => r.b), .99); $("#fTest").disabled = false; $("#state").textContent = "The network is now trained on your file. The scores below are still from the example data. Use “Train again” to go back."; $("#own").textContent = `Trained on ${num(tr.length)} rows, with ${num(hold.length)} held back to set the cut-off. Now choose the file to check.`; $("#far").disabled = true; verdict(); });
  };
  $("#fTest").onchange = async e => {
    const f = e.target.files[0]; if (!f || !own) return; const rows = await rowsOf(f); if (!rows.length) { $("#own").textContent = "No usable rows found in that file."; return; }
    results = rows.map((x, i) => ({ i: i + 1, x, kind: "own", r: D.score(model, x) })); const fl = results.filter(r => r.r.score > th).sort((a, b) => b.r.score - a.r.score);
    $("#own").textContent = `${fl.length} of ${num(rows.length)} rows flagged. The highest are listed above under Flagged events.`; $("#save").hidden = false;
    const show = fl.slice(0, 100); $("#flag").innerHTML = show.map((r, i) => `<tr data-i="${i}"><td><button style="min-height:0;padding:2px 8px">Row ${r.i}</button></td><td class="n">${r.r.score.toFixed(2)}</td><td>${reason(r.r)}</td>${r.x.map((v, j) => `<td class="n">${j === 0 ? v.toFixed(1) : num(v)}</td>`).join("")}</tr>`).join("");
    $("#flag").onclick = ev2 => { const t = ev2.target.closest("[data-i]"); if (t) { setEvent(show[+t.dataset.i].x); $("#hT").scrollIntoView(); } };
  };
  $("#save").onclick = () => U.download("deepdrift-results.csv", window.CSV.write(["row", "flagged", "drift", "main_reason"].concat(D.KEYS), results.map(r => [r.i, r.r.score > th ? "yes" : "no", r.r.score.toFixed(4), D.FEATURES[r.r.share.indexOf(Math.max(...r.r.share))]].concat(r.x))), "text/csv");
  $("#sample").onclick = () => { const w = rows => window.CSV.write(D.KEYS, rows.map(r => r.x.map((v, j) => j === 3 ? v : v.toFixed(2)))); U.download("normal-activity.csv", w(D.dataset(501, 1000, 0)), "text/csv"); setTimeout(() => U.download("activity-to-check.csv", w(D.dataset(502, 200, 3)), "text/csv"), 400); };
  $("#far").oninput = () => { if (!own) render(); };
  $("#again").onclick = () => { seed++; $("#far").disabled = false; $("#fTest").disabled = true; $("#fNorm").value = $("#fTest").value = ""; $("#own").textContent = ""; demo(); };
  demo();
})();
