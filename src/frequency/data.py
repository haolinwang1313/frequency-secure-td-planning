"""Read a study case and its sparse solution vector."""

import json, hashlib, gzip
from pathlib import Path
from types import SimpleNamespace

DATA = Path(__file__).resolve().parents[2] / "data"
INPUT = DATA / "inputs"
RAW = DATA / "solutions"


def job(plan):
    return "VRE-020_" + plan


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def config(scenario="VRE-020"):
    CASE = INPUT / (scenario + ".json")

    def tree(d):
        if all(k.isdigit() for k in d):
            return {int(k): v for k, v in d.items()}
        return SimpleNamespace(**d)

    return json.loads(CASE.read_text(encoding="utf8"), object_hook=tree)


def vector(name):
    row = load(RAW / (name + ".json"))
    path = RAW / (name + ".json.gz")
    if sha(path) != row["sha256"]:
        raise ValueError(name + " input or solution changed")
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    return row, {tuple(it[:-1]): it[-1] for it in data}
