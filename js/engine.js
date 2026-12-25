/* DeepDrift engine: synthetic telemetry, a small autoencoder, thresholds and explanations.
   No page access and no dependencies, so it runs in a browser, a worker or Node. */
(function (root) {
  "use strict";
  const FEATURES = ["File entropy", "CPU %", "Network KB", "Logins"], KEYS = ["entropy", "cpu", "net", "logins"];
  function rng(seed) { let s = seed >>> 0; const u = () => { s = (s + 0x6D2B79F5) >>> 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; const n = () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u()); return { u, n }; }

  /* Normal activity: one hidden "how busy is this user" value drives CPU, network and logins together. */
  function normal(r) {
    const a = r.n();
    return [clamp(4.2 + 0.45 * r.n(), 0, 8), clamp(22 + 9 * a + 2.5 * r.n(), 0, 100), Math.exp(5.6 + 0.8 * a + 0.22 * r.n()), Math.max(0, Math.round(5 + 2 * a + 0.6 * r.n()))];
  }
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const ATTACKS = {
    ransomware: { label: "Ransomware", hint: "Encrypts files: entropy and CPU jump", make: r => [clamp(7.8 + 0.12 * r.n(), 0, 8), clamp(88 + 5 * r.n(), 0, 100), Math.exp(4.8 + 0.4 * r.n()), Math.max(0, Math.round(4 + r.n()))] },
    exfil: { label: "Bulk data theft", hint: "A very large upload", make: r => [clamp(4.3 + 0.5 * r.n(), 0, 8), clamp(35 + 8 * r.n(), 0, 100), Math.exp(10.4 + 0.3 * r.n()), Math.max(0, Math.round(12 + 3 * r.n()))] },
    slow: { label: "Slow data theft", hint: "Each value looks ordinary, but a busy network on an idle machine does not", make: r => [clamp(4.2 + 0.45 * r.n(), 0, 8), clamp(14 + 2.5 * r.n(), 0, 100), Math.exp(6.75 + 0.2 * r.n()), Math.max(0, Math.round(3 + 0.7 * r.n()))] }
  };
  function dataset(seed, nNormal, nAttack) {
    const r = rng(seed), out = [];
    for (let i = 0; i < nNormal; i++) out.push({ x: normal(r), kind: "normal" });
    for (const k in ATTACKS) for (let i = 0; i < nAttack; i++) out.push({ x: ATTACKS[k].make(r), kind: k });
    return out;
  }

  /* Network volume is log-scaled, then everything is standardised with the NORMAL training data only. */
  const pre = x => [x[0], x[1], Math.log1p(Math.max(0, x[2])), x[3]];
  function fitScaler(rows) {
    const P = rows.map(pre), d = 4, mean = Array(d).fill(0), sd = Array(d).fill(0);
    P.forEach(p => p.forEach((v, j) => { mean[j] += v / P.length; })); P.forEach(p => p.forEach((v, j) => { sd[j] += (v - mean[j]) ** 2 / P.length; }));
    return { mean, sd: sd.map(v => Math.sqrt(v) || 1) };
  }
  const scale = (s, x) => pre(x).map((v, j) => (v - s.mean[j]) / s.sd[j]);

  /* 4-8-2-8-4 autoencoder: tanh hidden layers, a true two-value bottleneck, linear output, Adam. */
  const SIZES = [4, 8, 2, 8, 4];
  function train(rows, opt) {
    opt = Object.assign({ epochs: 40, batch: 64, lr: 0.005, seed: 1, onEpoch: null }, opt);
    const r = rng(opt.seed), scaler = fitScaler(rows), X = rows.map(x => scale(scaler, x)), L = SIZES.length - 1, W = [], B = [], loss = [];
    for (let l = 0; l < L; l++) { const lim = Math.sqrt(6 / (SIZES[l] + SIZES[l + 1])); W.push(Float64Array.from({ length: SIZES[l] * SIZES[l + 1] }, () => (r.u() * 2 - 1) * lim)); B.push(new Float64Array(SIZES[l + 1])); }
    const P = W.concat(B), G = P.map(p => new Float64Array(p.length)), M = P.map(p => new Float64Array(p.length)), V = P.map(p => new Float64Array(p.length)); let step = 0;
    const order = X.map((_, i) => i);
    for (let e = 0; e < opt.epochs; e++) {
      for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(r.u() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
      let sum = 0;
      for (let b = 0; b < order.length; b += opt.batch) {
        G.forEach(g => g.fill(0)); const end = Math.min(order.length, b + opt.batch), m = end - b;
        for (let q = b; q < end; q++) {
          const x = X[order[q]], A = forwardAll(W, B, x), out = A[L]; let d = out.map((v, j) => { const k = v - x[j]; sum += k * k / 4; return k / 2 / m; });
          for (let l = L - 1; l >= 0; l--) {
            const inp = A[l], ni = SIZES[l], no = SIZES[l + 1], back = new Array(ni).fill(0);
            for (let o = 0; o < no; o++) { G[L + l][o] += d[o]; for (let i = 0; i < ni; i++) { G[l][o * ni + i] += d[o] * inp[i]; back[i] += d[o] * W[l][o * ni + i]; } }
            d = l > 0 ? back.map((v, i) => v * (1 - inp[i] * inp[i])) : back;
          }
        }
        step++; const c1 = 1 - Math.pow(0.9, step), c2 = 1 - Math.pow(0.999, step);
        P.forEach((p, k) => { for (let i = 0; i < p.length; i++) { const g = G[k][i]; M[k][i] = 0.9 * M[k][i] + 0.1 * g; V[k][i] = 0.999 * V[k][i] + 0.001 * g * g; p[i] -= opt.lr * (M[k][i] / c1) / (Math.sqrt(V[k][i] / c2) + 1e-8); } });
      }
      loss.push(sum / X.length); if (opt.onEpoch) opt.onEpoch(e + 1, opt.epochs, sum / X.length);
    }
    return { scaler, W, B, loss };
  }
  function forwardAll(W, B, x) {
    const A = [x]; for (let l = 0; l < W.length; l++) { const ni = SIZES[l], no = SIZES[l + 1], y = new Array(no); for (let o = 0; o < no; o++) { let s = B[l][o]; for (let i = 0; i < ni; i++) s += W[l][o * ni + i] * A[l][i]; y[o] = l < W.length - 1 ? Math.tanh(s) : s; } A.push(y); }
    return A;
  }
  /* Drift score = mean squared rebuild error. The share per signal is the explanation. */
  function score(model, x) {
    const z = scale(model.scaler, x), out = forwardAll(model.W, model.B, z)[SIZES.length - 1], sq = z.map((v, j) => (v - out[j]) ** 2), t = sq.reduce((a, b) => a + b, 0);
    return { score: t / 4, share: sq.map(v => (t ? v / t : 0)), rebuilt: out, z, expected: out.map((v, j) => { const p = v * model.scaler.sd[j] + model.scaler.mean[j]; return j === 2 ? Math.max(0, Math.expm1(p)) : Math.max(0, p); }) };
  }
  const baseline = (scaler, x) => Math.max(...scale(scaler, x).map(Math.abs));
  const quantile = (a, q) => { const s = a.slice().sort((x, y) => x - y), i = (s.length - 1) * q, l = Math.floor(i); return s[l] + (s[Math.min(l + 1, s.length - 1)] - s[l]) * (i - l); };
  /* Area under the ROC curve from ranks; ties share a rank. */
  function auc(neg, pos) {
    const a = neg.map(v => [v, 0]).concat(pos.map(v => [v, 1])).sort((x, y) => x[0] - y[0]); let R = 0;
    for (let i = 0; i < a.length;) { let j = i; while (j < a.length && a[j][0] === a[i][0]) j++; const rank = (i + 1 + j) / 2; for (let k = i; k < j; k++) if (a[k][1]) R += rank; i = j; }
    return (R - pos.length * (pos.length + 1) / 2) / (pos.length * neg.length);
  }
  /* Set the threshold on held-back normal data, never on the test set. */
  function evaluate(rows, scoreOf, threshold) {
    const by = {}; rows.forEach(r => { const g = (by[r.kind] ||= { n: 0, hit: 0 }); g.n++; if (scoreOf(r) > threshold) g.hit++; });
    const fp = by.normal ? by.normal.hit : 0, atk = Object.keys(by).filter(k => k !== "normal"), tp = atk.reduce((s, k) => s + by[k].hit, 0), n = atk.reduce((s, k) => s + by[k].n, 0);
    return { by, fp, tp, attacks: n, recall: n ? tp / n : 0, precision: tp + fp ? tp / (tp + fp) : 0, falseRate: by.normal ? fp / by.normal.n : 0 };
  }
  const api = { FEATURES, KEYS, ATTACKS, SIZES, rng, normal, dataset, fitScaler, scale, train, score, baseline, quantile, auc, evaluate };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.DD = api;
})(typeof self !== "undefined" ? self : this);
