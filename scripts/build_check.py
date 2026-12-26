"""Substitute all stored variables, including generated rows. No optimization."""

import ast
import csv
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frequency.data import RAW, vector
from frequency.model import build
from frequency.separation import conditional, full_block


def check(name):
    meta, values = vector(name)
    z = build(*name.split("_", 1))
    g = z.g
    try:
        for key in meta["block_keys"]:
            block = ast.literal_eval(key)
            if z.joint:
                full_block(z, block)
            else:
                j, k, h = block
                t, i, *_ = z.events[j]
                mass = z.c.grid_step * k + sum(
                    z.mass[u] * round(values["u", t, u]) for u in z.U if u != i
                )
                conditional(z, j, k, h, mass)
        g.update()
        assert (g.NumVars, g.NumConstrs, g.NumBinVars) == (
            meta["variables"],
            meta["rows"],
            meta["binaries"],
        ), (name, g.NumVars, g.NumConstrs, meta["rows"])
        assert z.V.keys() == values.keys()
        x = np.empty(g.NumVars)
        for key, var in z.V.items():
            x[var.index] = values[key]

        def attr(key):
            return np.array(g.getAttr(key))

        gap = g.getA() @ x - attr("RHS")
        sense = attr("Sense")
        integers = x[attr("VType") != "C"]
        error = max(
            (attr("LB") - x).max(),
            (x - attr("UB")).max(),
            abs(integers - integers.round()).max(),
            gap[sense != ">"].max(),
            -gap[sense != "<"].min(),
        )
        cost = abs(g.ObjCon + attr("Obj") @ x - meta["UB"])
        assert np.isfinite(x).all() and error <= 1e-6 and cost <= 0.01, (name, error, cost)
        print(name, g.NumConstrs, g.NumVars, error, cost, flush=True)
        return error, cost
    finally:
        g.dispose()


if __name__ == "__main__":
    with (RAW / "manifest.csv").open() as stream:
        result = [check(r["case"]) for r in csv.DictReader(stream) if r["group"] == "main"]
    assert len(result) == 27
    print("Max residual and cost error (USD)", np.max(result, axis=0))
