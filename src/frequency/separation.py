"""Separate violated trajectories outside the branch-and-bound tree."""

import numpy as np
from itertools import product
import gurobipy as gp


def coeff(z):
    j = np.arange(1, 81, dtype=float)
    if z.delay:
        return np.minimum((j - 0.5) / 40, 1), np.r_[0.09, 0.55, 0.96, np.ones(77)]
    return np.minimum((j - 0.5) / 40, 1), np.minimum((j - 0.5) / 2, 1)


def simulate(z, x):
    L, P, F, M = x.T
    y = np.zeros(len(x))
    out = []
    for a, b in zip(*coeff(z)):
        y = y + 0.25 * (L - a * P - b * F - z.damping * y) / (M + (0.125 * z.damping))
        out.append(y)
    return np.array(out).T


def limits(z):
    lim = np.full(80, 0.50)
    lim[0] = z.rate / 4
    return lim


def full_block(z, j):
    # Exact binary-continuous products for the entire 80-step event.
    assert j not in z.blocks and z.stage >= 2
    t, i, L, P, D, F = z.events[j]
    add = z.g.addConstr
    constant = 0
    terms = list(z.bits)
    for h in z.U:
        if h == i:
            continue
        v = z.V["u", t, h]
        if v.LB == v.UB:
            constant += z.mass[h] * v.LB
        else:
            terms.append((v, z.mass[h]))
    yold = prodold = 0
    block = []
    for step, (a, b, hi) in enumerate(zip(*coeff(z), limits(z)), 1):
        y = z.var("y", t, i, step, ub=hi)
        prod = constant * y
        for r, (binary, w) in enumerate(terms):
            q = z.var("mul", t, i, step, r, ub=hi)
            add(q <= hi * binary)
            add(q <= y)
            add(q >= y - hi * (1 - binary))
            prod += w * q
        add(prod - prodold == 0.25 * (L - a * P - b * (D + F) - (z.damping / 2) * (yold + y)))
        block.append(y)
        yold, prodold = y, prod
    z.blocks[j] = block


def conditional(z, j, k, h, mass):
    # At k neither escape indicator can be 1. At any other grid point 1 suffices.
    if k not in z.exceptions:
        left = z.var("lt", k, kind="B")
        right = z.var("gt", k, kind="B")
        N = z.c.grid_max + 1
        z.g.addConstr(z.k <= k - 1 + N * (1 - left))
        z.g.addConstr(z.k >= k + 1 - N * (1 - right))
        z.exceptions[k] = left + right
    a, b, c = simulate(z, np.c_[np.eye(3), np.full(3, mass)])[:, h]
    _, _, L, P, D, F = z.events[j]
    z.g.addConstr(
        a * L + b * P + c * (D + F)
        <= limits(z)[h] + a * max(u.p_max_mw for u in z.U.values()) * z.exceptions[k]
    )
    z.blocks[j, k, h] = []


def controls(z):
    v = z.V
    vals = []
    k = 0 if z.eco else round(z.k.X)
    for t in z.T:
        total = sum(z.mass[i] * round(v["u", t, i].X) for i in z.U) + z.c.grid_step * k
        avail = sum(v["ru", t, i].X for i in z.U) + sum(a.V["du", t].X for a in z.parts)
        for i in z.U:
            L = v["p", t, i].X
            if z.eco:
                P = min(L, avail - v["ru", t, i].X)
                F = 0.0
            else:
                P, F = v["pri", t, i].X, v["dcall", t, i].X + v["tcall", t, i].X
            vals.append((L, P, F, total - z.mass[i] * round(v["u", t, i].X)))
    return np.array(vals)


def criterion(z, rule):
    g = z.g
    cuts = []
    for t, i, L, P, F, M in z.events:
        l, p, f, m = L.X, P.getValue() if hasattr(P, "getValue") else P.X, F.getValue(), M.getValue()
        if rule in ("native", "zero"):
            # Nadir is the supremum of the integrated residual. Each fixed time is a valid supporting row.
            x = (
                l / max(2 * f + p / 10, 1e-15)
                if l <= f + p / 20
                else min(10.0, 10 * (l - f) / max(p, 1e-15))
            )
            for h, lim in [(x, 0.5)] if rule == "native" else [(x, 0.5), (min(0.25, x), 0.0625)]:
                b = h * h if h <= 0.5 else h - 0.25
                if h * l - 0.05 * h * h * p - b * f - lim * m > 2e-7:
                    cuts.append((t, i, h, lim))
                    g.addConstr(h * L - 0.05 * h * h * P - b * F <= lim * M)
    return cuts


def enumerate_rows(z):
    # Each grid point has its own optimization; enumerate every local commitment mask.
    assert z.small and len(z.grid) == 1
    grid = z.grid[0] * z.c.grid_step
    for j, (t, i, L, P, D, F) in enumerate(z.events):
        optional = [h for h in z.U if h != i and z.V["u", t, h].LB != z.V["u", t, h].UB]
        fixed = grid + sum(z.mass[h] * z.V["u", t, h].LB for h in z.U if h != i and h not in optional)
        for mask in product([0, 1], repeat=len(optional)):
            mass = fixed + sum(z.mass[h] * v for h, v in zip(optional, mask))
            mismatch = gp.quicksum(
                1 - z.V["u", t, h] if v else z.V["u", t, h] for h, v in zip(optional, mask)
            )
            # Direct substitution over all 80 steps, without any inertia product variables.
            co = np.zeros(3)
            for k in range(80):
                co = (
                    (mass - 18.75) * co
                    + 0.25 * np.array([1.0, -min(1.0, (2 * k + 1) / 80), -min(1.0, (2 * k + 1) / 4)])
                ) / (mass + 18.75)
                limit = 0.0625 if not k else 0.5
                bound = limit / co[0]
                if bound >= z.U[i].p_max_mw:
                    continue  # even without response this step cannot bind
                z.g.addConstr(
                    L + co[1] / co[0] * P + co[2] / co[0] * (D + F) <= bound + z.U[i].p_max_mw * mismatch
                )
        z.blocks[j] = []


def solve(z, target, method="outer"):
    # Explicit entry point for a new solve. Verification never calls this function.
    g = z.g
    g.Params.MIPGap = target
    assert method == "outer" or (z.small and method in ("enumeration", "full"))
    if method == "enumeration":
        enumerate_rows(z)
    elif method == "full":
        for j in range(len(z.events)):
            full_block(z, j)
    elif z.joint and not z.eco and z.rule == "reference":
        seed = int(
            np.argmax([z.c.regime.reference_dispatch[t][list(z.U).index(i)] for t, i, *_ in z.events])
        )
        full_block(z, seed)
    for _ in range(128):
        g.optimize()
        if g.Status != 2:
            raise RuntimeError(g.Status)
        if z.eco:
            break
        if z.rule in ("native", "zero"):
            if not criterion(z, z.rule):
                break
            continue
        x = controls(z)
        over = simulate(z, x) - limits(z)
        bad = np.flatnonzero(over.max(1) > 1e-7)
        if not len(bad):
            break
        assert method == "outer"
        if z.joint:
            for j in sorted(bad, key=lambda k: -over[k].max())[:2]:
                full_block(z, int(j))
        else:
            for j in bad:
                conditional(z, int(j), round(z.k.X), int(over[j].argmax()), x[j, 3])
        g.update()
    else:
        raise RuntimeError("separation limit")
    return g.ObjVal
