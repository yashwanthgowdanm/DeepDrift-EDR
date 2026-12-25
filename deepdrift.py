"""DeepDrift: flag unusual endpoint activity with an autoencoder and explain each alert.

    pip install -r requirements.txt
    python deepdrift.py                 # prints results, saves deepdrift.png

All telemetry is synthetic. The website in this repo runs the same idea in the browser.
"""
import argparse

import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["File entropy", "CPU %", "Network KB (log)", "Logins"]
ATTACKS = ["ransomware", "bulk data theft", "slow data theft"]


def normal(rng, n):
    """Normal use: how busy the user is drives CPU, network and logins together."""
    busy = rng.normal(size=n)
    return np.column_stack([
        np.clip(rng.normal(4.2, 0.45, n), 0, 8),
        np.clip(22 + 9 * busy + rng.normal(0, 2.5, n), 0, 100),
        np.log1p(np.exp(5.6 + 0.8 * busy + rng.normal(0, 0.22, n))),
        np.maximum(0, np.round(5 + 2 * busy + rng.normal(0, 0.6, n))),
    ])


def attack(rng, kind, n):
    entropy, cpu, net, logins = {
        "ransomware": ((7.8, 0.12), (88, 5), (4.8, 0.4), (4, 1)),
        "bulk data theft": ((4.3, 0.5), (35, 8), (10.4, 0.3), (12, 3)),
        # Each value is ordinary alone. A busy network on an idle machine is not.
        "slow data theft": ((4.2, 0.45), (14, 2.5), (6.75, 0.2), (3, 0.7)),
    }[kind]
    return np.column_stack([
        np.clip(rng.normal(*entropy, n), 0, 8), np.clip(rng.normal(*cpu, n), 0, 100),
        np.log1p(np.exp(rng.normal(*net, n))), np.maximum(0, np.round(rng.normal(*logins, n))),
    ])


def build():
    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input((4,)), layers.Dense(8, "tanh"), layers.Dense(2, "tanh", name="bottleneck"),
        layers.Dense(8, "tanh"), layers.Dense(4),
    ])
    model.compile(tf.keras.optimizers.Adam(0.005), "mse")
    return model


def run(seed=42, false_alarm_rate=0.01, epochs=40):
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    train, held_back, test_normal = normal(rng, 5000), normal(rng, 2000), normal(rng, 2000)
    tests = {k: attack(rng, k, 100) for k in ATTACKS}

    scaler = StandardScaler().fit(train)          # normal training data only
    model = build()
    z = scaler.transform(train)
    model.fit(z, z, epochs=epochs, batch_size=64, verbose=0)

    def errors(x):
        s = scaler.transform(x)
        return (s - model.predict(s, verbose=0)) ** 2

    # The cut-off comes from held-back NORMAL data. Taking a percentile of the test set
    # would cap the catch rate at whatever share of the test set it lets through.
    cutoff = np.quantile(errors(held_back).mean(1), 1 - false_alarm_rate)
    e_normal, e_attack = errors(test_normal), {k: errors(v) for k, v in tests.items()}
    return {
        "cutoff": float(cutoff),
        "false_alarms": float((e_normal.mean(1) > cutoff).mean()),
        "caught": {k: float((e.mean(1) > cutoff).mean()) for k, e in e_attack.items()},
        "auc": float(roc_auc_score(np.r_[np.zeros(len(e_normal)), np.ones(300)], np.r_[e_normal.mean(1), *[e.mean(1) for e in e_attack.values()]])),
        "why": {k: e.sum(0) / e.sum() for k, e in e_attack.items()},
        "scores": (e_normal.mean(1), {k: e.mean(1) for k, e in e_attack.items()}),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--false-alarms", type=float, default=0.01, help="share of normal events allowed to alert")
    a = ap.parse_args()
    r = run(a.seed, a.false_alarms)
    print(f"Cut-off {r['cutoff']:.3f}   false alarms {r['false_alarms']:.1%}   AUC {r['auc']:.3f}")
    for k in ATTACKS:
        top = np.argsort(r["why"][k])[::-1][:2]
        print(f"  {k:16} caught {r['caught'][k]:4.0%}   mainly: " + ", ".join(f"{FEATURES[i]} {r['why'][k][i]:.0%}" for i in top))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bins = np.logspace(-4, 2, 50)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(r["scores"][0], bins, color="#257de0", label="Normal events")
    ax.hist(np.concatenate(list(r["scores"][1].values())), bins, color="#f47230", label="Attack events")
    ax.axvline(r["cutoff"], color="#191919", ls="--", label="Cut-off")
    ax.set(xscale="log", xlabel="Drift score", ylabel="Events")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig("deepdrift.png", dpi=150, bbox_inches="tight")
    print("Saved deepdrift.png")


if __name__ == "__main__":
    main()
