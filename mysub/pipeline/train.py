#!/usr/bin/env python3
"""Train the starter decoder of every session and write models/linear.json.

Usage: train.py <data_dir> <session> ...
Per session, a ridge regression from the leaky-integrated spikes of the 96 channels to the velocity, fitted on the
training block. The leak K and the ridge strength are chosen on the validation block; K is one value for all sessions,
because it is part of the netlist (neat_config.vh). The weights are rounded to 8 bits, and the read-out constants are
fitted again on the outputs of the integer model, so that they match the circuit. Uses the training and validation
blocks only; no random numbers.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from linear import MODEL, leaky, load, outputs, predict, r2  # noqa: E402

K_CHOICES = range(3, 8)                    # the integrator remembers about 2^K bins: 32 to 512 ms
ALPHA_CHOICES = 10.0 ** np.arange(-6, 1)   # ridge strength, relative to the mean diagonal of the Gram matrix


def ridge(spikes, vel, blocks, k):
    """The best ridge regression on the validation block: (validation R², alpha, weights of shape 96 x 2)."""
    features = leaky(spikes[: blocks["val"][-1] + 1], k)
    train = features[blocks["train"]]
    mean_f, mean_v = train.mean(axis=0), vel[blocks["train"]].mean(axis=0)
    centred = train - mean_f
    gram = np.einsum("ti,tj->ij", centred, centred)       # centred.T @ centred in numpy's own loop, without BLAS
    cross = centred.T @ (vel[blocks["train"]] - mean_v)
    best = None
    for alpha in ALPHA_CHOICES:
        w = np.linalg.solve(gram + alpha * np.trace(gram) / len(gram) * np.eye(len(gram)), cross)
        score = r2((features[blocks["val"]] - mean_f) @ w + mean_v, vel[blocks["val"]])
        if best is None or score > best[0]:
            best = (score, float(alpha), w)
    return best


def line(x, y):
    """Least-squares a, b of y = a x + b. math.fsum rounds exactly: the same bits on every run and machine."""
    mean_x, mean_y = math.fsum(x) / len(x), math.fsum(y) / len(y)
    a = math.fsum((x - mean_x) * (y - mean_y)) / math.fsum((x - mean_x) ** 2)
    return [a, mean_y - a * mean_x]


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    data = {s: load(Path(sys.argv[1]) / f"{s}.npz") for s in sys.argv[2:]}
    fits = {k: {s: ridge(*data[s], k) for s in data} for k in K_CHOICES}
    print("validation R² for each leak K:  " + "  ".join(data))
    for k in K_CHOICES:
        print(f"K={k}:".ljust(32) + "  ".join(f"{fits[k][s][0]:.4f}".rjust(len(s)) for s in data))
    k = max(K_CHOICES, key=lambda k: np.mean([fits[k][s][0] for s in data]))
    model = {"K": k, "sessions": {}}
    for s, (spikes, vel, blocks) in data.items():
        _, alpha, w = fits[k][s]
        w8 = np.round(w * 127 / np.abs(w).max(axis=0)).astype(int)      # 8 bits per axis, one scale each
        weights = {"x": w8[:, 0].tolist(), "y": w8[:, 1].tolist()}
        out = outputs(spikes[blocks["train"]], weights, k)
        affine = {axis: line(out[:, i], vel[blocks["train"], i]) for i, axis in enumerate("xy")}
        score = r2(predict(outputs(spikes[blocks["val"]], weights, k), affine), vel[blocks["val"]])
        model["sessions"][s] = {"alpha": alpha, "r2_val": score, "weights": weights, "affine": affine}
        print(f"{s}: K={k} alpha={alpha:g}, validation R² of the integer model {score:.4f}")
    MODEL.parent.mkdir(exist_ok=True)
    MODEL.write_text(json.dumps(model, indent=1) + "\n")


if __name__ == "__main__":
    main()
