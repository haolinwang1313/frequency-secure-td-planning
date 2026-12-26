"""Start a new planning solve only when explicitly invoked."""

import argparse
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from frequency.data import RAW, load
from frequency.model import build
from frequency.separation import solve

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=sorted(p.stem for p in RAW.glob("VRE-*.json")))
    args = parser.parse_args()
    recorded = load(RAW / (args.case + ".json"))
    z = build(*args.case.split("_", 1))
    z.g.Params.Threads = recorded["threads"]
    path = ROOT / "build" / (args.case + ".json.gz")
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    cost = solve(z, recorded["target"])
    with gzip.open(path, "xt") as stream:
        json.dump([[*key, var.X] for key, var in z.V.items()], stream)
    print("Annual cost in USD", cost)
