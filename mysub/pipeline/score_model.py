#!/usr/bin/env python3
"""Score the integer model on a block of every session: the R² that the circuit gets there, in seconds.

Usage: score_model.py <data_dir> [--test]     (data_dir: data/prepared)
Without --test it scores the validation block: the number to compare your ideas with while you develop. With --test
it scores the test block, which gives the score of the challenge. Choosing among trained models by their test score
is allowed (RULES.md, section 5).
Each block runs from reset, as in the testbench, with the weights and read-out constants of models/linear.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from linear import MODEL, load, outputs, predict, r2  # noqa: E402


def main():
    arguments = [a for a in sys.argv[1:] if a != "--test"]
    if len(arguments) != 1 or arguments[0].startswith("-"):
        sys.exit(__doc__)
    block = "test" if "--test" in sys.argv[1:] else "val"
    name = {"test": "test", "val": "validation"}[block]
    model = json.loads(MODEL.read_text())
    scores = []
    for session, params in model["sessions"].items():
        spikes, vel, blocks = load(Path(arguments[0]) / f"{session}.npz")
        bins = blocks[block]
        scores.append(r2(predict(outputs(spikes[bins], params["weights"], model["K"]), params["affine"]), vel[bins]))
        print(f"{session}: {name} R² {scores[-1]:.4f} ({len(bins)} bins)")
    print(f"mean {name} R² {np.mean(scores):.4f}")


if __name__ == "__main__":
    main()
