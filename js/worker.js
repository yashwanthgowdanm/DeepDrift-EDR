/* Trains off the main thread so the page stays responsive. */
importScripts("engine.js");
self.onmessage = e => { const t = performance.now(), m = self.DD.train(e.data.rows, { seed: e.data.seed, onEpoch: (n, of) => { if (n % 4 === 0) self.postMessage({ progress: n / of }); } }); self.postMessage({ model: m, ms: Math.round(performance.now() - t) }); };
