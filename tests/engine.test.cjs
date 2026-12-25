const test = require("node:test"), assert = require("node:assert"), D = require("../js/engine.js"), CSV = require("../js/csv.js");
const model = D.train(D.dataset(11, 3000, 0).map(r => r.x), { seed: 1 });
const val = D.dataset(12, 2000, 0), rows = D.dataset(13, 2000, 100), th = D.quantile(val.map(r => D.score(model, r.x).score), 0.99);
const e = D.evaluate(rows, r => D.score(model, r.x).score, th);
test("training lowers the error", () => assert.ok(model.loss.at(-1) < model.loss[0] * 0.3));
test("every attack type is caught at least 90% of the time", () => Object.keys(D.ATTACKS).forEach(k => assert.ok(e.by[k].hit >= 90, k + " " + e.by[k].hit)));
test("false alarms stay near the 1% limit", () => assert.ok(e.falseRate < 0.025, String(e.falseRate)));
test("the network beats the simple rule on slow theft", () => {
  const t = D.quantile(val.map(r => D.baseline(model.scaler, r.x)), 0.99), b = D.evaluate(rows, r => D.baseline(model.scaler, r.x), t); assert.ok(b.by.slow.hit < 20 && e.by.slow.hit > 90);
});
test("more attacks in the test set do not lower the catch rate", () => { const m = D.evaluate(D.dataset(14, 2000, 600), r => D.score(model, r.x).score, th); assert.ok(m.recall > 0.9); });
test("explanation shares add up, and entropy leads for a file-encryption event", () => {
  const s = D.score(model, [7.9, 20, 270, 5]); assert.ok(Math.abs(s.share.reduce((a, b) => a + b) - 1) < 1e-9); assert.equal(s.share.indexOf(Math.max(...s.share)), 0);
});
test("same seed, same model", () => { const a = D.train(D.dataset(1, 300, 0).map(r => r.x), { epochs: 2 }), b = D.train(D.dataset(1, 300, 0).map(r => r.x), { epochs: 2 }); assert.deepEqual(a.loss, b.loss); });
test("AUC handles ties and perfect ranking", () => { assert.equal(D.auc([1, 2], [3, 4]), 1); assert.equal(D.auc([1, 1], [1, 1]), 0.5); });
test("CSV reading and safe writing", () => { assert.deepEqual(CSV.parse('a;b\n1;"x;y"\r\n'), [{ a: "1", b: "x;y" }]); assert.equal(CSV.write(["a"], [["=1+1"], [-2]]), "a\n'=1+1\n-2\n"); });
