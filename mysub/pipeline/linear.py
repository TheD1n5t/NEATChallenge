"""The starter decoder in Python: the features for training and the integer arithmetic of rtl/neat_decoder.v.

Per 4 ms bin, for each axis (x, y), with w the signed 8-bit weights of the 96 channels:
  acc = the sum of w[c] over the channels c that fired in the bin
  s   = s - (s >> K) + acc          (>> shifts right and rounds down, like >>> in the circuit)
  out = s                           the circuit's output; the host computes the velocity a * out + b
The model file models/linear.json holds K, and per session the weights and the read-out constants a, b.
"""
import sys
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parent.parent / "models" / "linear.json"


def load(npz):
    """Spikes (bins x 96, True where the channel fired), velocity (bins x 2) and the bins of each block."""
    if not Path(npz).is_file():
        sys.exit(f"{npz} does not exist. Prepare the data first: data/download.sh, then data/make_all.sh (the quick "
                 "start of the challenge's README.md).")
    data = np.load(npz)
    blocks = {name: data["ind_" + name] for name in ("train", "val", "test")}
    return data["spikes"] > 0, data["vel"].astype(np.float64), blocks


def leaky(spikes, k):
    """The spikes of each channel through the integrator, in floating point: the features of the regression."""
    r = 1.0 - 2.0 ** -k
    features = np.empty(spikes.shape)
    s = np.zeros(spikes.shape[1])
    for t in range(len(spikes)):
        s = r * s + spikes[t]
        features[t] = s
    return features


def outputs(spikes, weights, k):
    """The circuit's outputs for a block of bins from reset, bit for bit: (bins x 2) integers."""
    w = np.array([weights["x"], weights["y"]], dtype=np.int32).T
    acc = spikes.astype(np.int32) @ w
    out = np.empty(acc.shape, dtype=np.int64)
    for i in range(2):
        s, column = 0, []
        for a in acc[:, i].tolist():          # Python integers: >> rounds down, as in the circuit
            s = s - (s >> k) + a
            column.append(s)
        out[:, i] = column
    return out


def predict(out, affine):
    """The velocity the host computes from the outputs: a * out + b per axis."""
    return np.stack([affine[axis][0] * out[:, i] + affine[axis][1] for i, axis in enumerate("xy")], axis=1)


def r2(prediction, label):
    """NeuroBench R²: the mean over the two axes of 1 - SSres / (N var(label))."""
    return float(np.mean([1.0 - np.sum((label[:, i] - prediction[:, i]) ** 2) / (label[:, i].var() * len(label))
                          for i in range(2)]))
