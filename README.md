# DeepDrift

A small neural network learns what normal computer activity looks like, flags what doesn't fit, and shows which signal gave it away.

**Live demo:** https://yashwanthgowdanm.github.io/DeepDrift-EDR/ (trains in your browser in about a second)

![Drift scores for normal and attack events](deepdrift.png)

## How it works

1. **Learn.** A 4-8-2-8-4 autoencoder trains on normal events only: file entropy, CPU, network volume and logins. The two-value middle layer forces it to learn how the signals move together.
2. **Score.** Each new event is rebuilt from that middle layer. The rebuild error is its drift score.
3. **Decide.** The cut-off is set on held-back normal events, to allow about 1% false alarms.
4. **Explain.** Each signal's share of the error shows why an event was flagged.

## Results on synthetic data

`python deepdrift.py`, seed 42:

| | |
|---|---|
| Ransomware, bulk theft and slow theft caught | 100% each (100 events per type) |
| False alarms | 1.0% of 2,000 normal events |
| AUC | 1.000 |

The website also compares the network with a simple rule that flags any single extreme value. Both catch ransomware and bulk theft. Only the network catches slow theft, where every value looks ordinary but the combination doesn't.

**Limits.** All events are made up, and slow theft was designed to test this exact weakness. The scores show how the method behaves, not how it would do on a real network.

## What changed from the first version

The first version reported 1.00 precision and 0.68 recall. That recall came from the cut-off, not the model: it flagged the top 5% of the test set (54 rows) while 80 rows were attacks, so recall could not pass 0.675. The scaler had also seen the attack data. Both are fixed, and `DeepDrift.pdf` describes the original version.

## Run it

```bash
pip install -r requirements.txt && python deepdrift.py   # TensorFlow version
python3 -m http.server 8000                              # website, at http://localhost:8000
node --test tests/*.test.cjs                             # also runs on every push
```

The website uses no libraries. `js/engine.js` holds the network and training code. You can train it on your own CSV files, which never leave the device. After changing files, bump `VERSION` in `sw.js`.
