#!/usr/bin/env python3
"""Write the files of one session for the circuit, and its read-out constants into submission.json.

Usage: generate.py <session>
From models/linear.json (train.py) it writes:
  rtl/gen/<session>/neat_config.vh    `define NEAT_K, the leak: the same file for every session
  rtl/gen/<session>/neat_weights.hex  the configuration image: word c holds the two weights of channel c, x in bits
                                      7:0 and y in bits 15:8, in two's complement
  submission.json                     sessions.<session>.affine, the read-out constants
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from linear import MODEL  # noqa: E402

BASE = Path(__file__).resolve().parent.parent


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    session = sys.argv[1]
    model = json.loads(MODEL.read_text())
    params = model["sessions"][session]
    out = BASE / "rtl" / "gen" / session
    out.mkdir(parents=True, exist_ok=True)
    (out / "neat_config.vh").write_text(f"`define NEAT_K {model['K']}   // the leak: s = s - (s >>> NEAT_K) + acc\n")
    image = ["// word c: the weights of channel c, x in bits 7:0 and y in bits 15:8"]
    for c, (wx, wy) in enumerate(zip(params["weights"]["x"], params["weights"]["y"])):
        image.append(f"@{c:02x} {(wy & 0xFF) << 8 | (wx & 0xFF):08x}")
    (out / "neat_weights.hex").write_text("\n".join(image) + "\n")
    path = BASE / "submission.json"
    submission = json.loads(path.read_text())
    submission.setdefault("sessions", {}).setdefault(session, {})["affine"] = params["affine"]
    path.write_text(json.dumps(submission, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out}/ (K={model['K']}, {len(image) - 1} words) and the read-out constants of {session}")


if __name__ == "__main__":
    main()
