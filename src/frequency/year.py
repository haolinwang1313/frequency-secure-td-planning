"""Independent passive-day physics, cost and RK4 checks. No optimizer imports."""

import csv
import numpy as np
from .data import config, job, vector, INPUT

C = config()
U = C.units
I = list(range(len(U)))
T = list(range(24))
D = [111, 6]


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def par(k):
    return np.array([getattr(a, k) for a in U], float)


def profile():
    a = read(INPUT / "profiles.csv")
    arr = np.array([[float(r[k]) for k in ("load_MW", "pv_MW", "wind_MW", "pv_cf")] for r in a]).reshape(
        366, 24, 4
    )
    plan = np.sum(list(C.tx.load_profile_mw.values()), 0)
    pcc = read(INPUT / "passive.csv")
    peak = max(float(q["dso_native_gross_load_mw"]) for q in pcc)
    sun = max(float(q["dso_native_pv_mw"]) for q in pcc)
    arr[:, :, 3] = arr[:, :, 3] * sun - arr[:, :, 0] * peak / plan.max()
    passive = np.column_stack(
        [plan, *[q.power for q in C.vre], [float(q["fixed_pcc_injection_mw"]) for q in pcc]]
    ).reshape(2, 24, 4)
    assert np.max(abs(arr[D, :, 1:3] - passive[:, :, 1:3])) < 1e-5
    return [r["date"] for r in a[::24]], arr, passive


def hardware(p):
    r, x = vector(job(p))
    return dict(
        name=p,
        M=r["M_add"],
        cap=r["TSO_MW"],
        energy=r["TSO_MWh"],
        tx=[round(x["tx", l.line_id]) for l in C.tx_lines],
        sha=r["sha256"],
    )


def waves(L, P, F, M, reported=None):
    L, P, F, M = [np.asarray(x).flatten() for x in (L, P, F, M)]
    assert min(M) > 0
    y = np.zeros_like(M)
    disc = y.copy()
    mismatch = 0.0
    for j in range(80):
        y += 0.25 * (L - P * min(1, (j + 0.5) / 40) - F * min(1, (j + 0.5) / 2) - 150 * y) / (M + 18.75)
        if j == 0:
            rd = y * 4
        disc = np.maximum(disc, y)
    # On each affine segment, RK4 on y minus its linear particular solution
    # multiplies by R4(-dt/tau) per step. Sample the two nodes bracketing its peak.
    tau = M / 150
    dt = 0.0025
    x = -dt / tau
    ln = np.log1p(x + x * x / 2 + x**3 / 6 + x**4 / 24)
    exact = np.zeros_like(M)
    rk = exact.copy()
    high = rk.copy()
    peak = rk.copy()
    tm = rk.copy()
    for t, w, slope in [(0.0, 0.5, P / 10 + 2 * F), (0.5, 9.5, P / 10), (10.0, 10.0, 0 * P)]:
        force = L - P * min(1, t / 10) - F * min(1, 2 * t)
        A = (force + tau * slope) / 150

        def at(h):
            return A - h * slope / 150 + (exact - A) * np.exp(-h / tau)

        def step(n):
            return A - n * dt * slope / 150 + (rk - A) * np.exp(ln * n)

        z = np.divide(force - 150 * exact, tau * slope, out=np.zeros_like(P), where=slope > 0)
        h = np.where(slope > 0, np.minimum(w, tau * np.log1p(np.maximum(z, 0))), w)
        val = at(h)
        tm = np.where(val > high, t + h, tm)
        high = np.maximum(val, high)
        n = np.floor(h / dt)
        peak = np.maximum.reduce([peak, step(n), step(np.minimum(n + 1, w / dt)), step(w / dt)])
        if t == 0:
            rate = 4 * step(100)
        rk = step(w / dt)
        exact = at(w)
        mismatch = max(mismatch, float(max(abs(exact - rk))))
    assert mismatch < 1e-7
    held = (L - P - F) / 150
    bad = (rate > 0.2500001) | (high > 0.5000001) | (held > 0.2000001)
    dbad = (rd > 0.2500001) | (disc > 0.5000001) | (held > 0.2000001)
    severity = np.maximum.reduce([rate / 0.25, high / 0.5, held / 0.2])
    j = int(severity.argmax())
    if reported is not None:
        # At ties, check the published trip against the global maximum before comparing its dispatch.
        hour, unit = reported
        index = hour * len(U) + [a.generator_id for a in U].index(unit)
        if index != j:
            assert severity[j] - severity[index] < 1e-12
            j = index
    return (
        dict(
            pairs=len(L),
            positive=int(sum(L > 1e-8)),
            fail=int(sum(bad)),
            disc_fail=int(sum(dbad)),
            rate_fail=int(sum(rate > 0.2500001)),
            nadir_fail=int(sum(high > 0.5000001)),
            held_fail=int(sum(held > 0.2000001)),
            rate=max(rate),
            drop=max(high),
            held=max(held),
            max_LM=max(L / M),
            min_M=min(M),
            disc_rate=max(rd),
            disc_drop=max(disc),
            max_rk_err=mismatch,
            peak_sampling=max(abs(high - peak)),
            worst_t=j // 32,
            worst_g=U[j % 32].generator_id,
            L=L[j],
            P=P[j],
            F=F[j],
            M=M[j],
        ),
        np.where(bad | dbad)[0],
        tm,
    )


def evaluate(h, data, v, reported=None):
    u, p, r = v["u"], v["p"], v["r"]
    mass = par("p_max_mw") * par("inertia_constant_s") / 25
    M = h["M"] + (u @ mass)[:, None] - u * mass
    av = r.sum(1)[:, None] - r
    F = np.minimum(h["cap"], p)
    P = np.minimum(p - F, av)
    a, b, t = waves(p, P, F, M, reported)
    a["post_viol"] = int(np.sum(av + 1e-6 < data[:, 0, None] * 0.02))
    a["safe"] = not len(b) and not a["post_viol"]
    return a, b, t


def verify(h, data, v, ub, secure, locked=None, reported=None):
    u, y, z, p, r, d, vr, ang, bflow = [v[k] for k in "u y z p r d vr ang flow".split()]
    tx = C.tx
    err = {}

    def test(k, *args):
        err[k] = max(err.get(k, 0), *(float(np.max(a)) for a in args))

    for q in [u, y, z]:
        test("binary", abs(q - np.rint(q)), q - 1, -q)
    if locked is not None:
        test("fixed", abs(u - locked))
    test("commit", abs(u - np.vstack((par("initially_online"), u[:-1])) - y + z), y + z - 1)
    for i, a in enumerate(U):
        for seq, n, cap in [(y, a.min_up_hours, u), (z, a.min_down_hours, 1 - u)]:
            test("span", np.convolve(seq[:, i], np.ones(n))[:24] - cap[:, i])
    test(
        "gen",
        -p,
        -r,
        -d,
        p + r - u * par("p_max_mw"),
        u * par("p_min_mw") + d - p,
        r - u * par("reserve_up_max_mw"),
        d - u * par("reserve_down_max_mw"),
    )
    test(
        "ramp",
        np.diff(p, axis=0) - par("ramp_up_mw_per_hour") - y[1:] * par("p_max_mw"),
        -np.diff(p, axis=0) - par("ramp_down_mw_per_hour") - z[1:] * par("p_max_mw"),
    )
    test("reserve", 0.02 * data[:, 0] - r.sum(1), 0.005 * data[:, 0] - d.sum(1))
    if secure:
        test("post", 0.02 * data[:, 0, None] - r.sum(1)[:, None] + r)
    test("angle", abs(ang[:, 0]), abs(ang) - 3.14)
    test("VRE", -vr, vr - data[:, 1:3])
    frac = np.array([tx.load_profile_mw[b][0] for b in tx.buses])
    frac /= frac.sum()
    inj = -data[:, 0, None] * frac
    for i, a in enumerate(U):
        inj[:, a.bus_id - 1] += p[:, i]
    for j, a in enumerate(C.vre):
        inj[:, a.bus - 1] += vr[:, j]
    inj[:, tx.pcc_bus_id - 1] += data[:, 3]
    for j, l in enumerate(C.tx_lines):
        f = l.value_1 * (ang[:, l.from_bus - 1] - ang[:, l.to_bus - 1])
        test("flow", abs(f - bflow[:, j]), abs(f) - l.capacity - h["tx"][j] * l.increment)
        inj[:, l.from_bus - 1] -= f
        inj[:, l.to_bus - 1] += f
    test("balance", abs(inj))
    cost = dict(
        fuel=(p * par("marginal_cost_per_mwh")).sum(),
        no_load=(u * par("no_load_cost_per_hour")).sum(),
        startup=(y * par("startup_cost_per_start")).sum(),
        shutdown=(z * par("shutdown_cost_per_stop")).sum(),
        reserve=(
            r * par("upward_reserve_cost_per_mw_hour") + d * par("downward_reserve_cost_per_mw_hour")
        ).sum(),
        renewable=sum(
            (vr[:, j] * a.cost + (data[:, 1 + j] - vr[:, j]) * a.curt).sum() for j, a in enumerate(C.vre)
        ),
    )
    diff = abs(sum(cost.values()) - ub)
    a, b, t = evaluate(h, data, v, reported)
    if secure:
        test(
            "response",
            a["rate"] - 0.25,
            a["disc_rate"] - 0.25,
            a["drop"] - 0.5,
            a["disc_drop"] - 0.5,
            a["held"] - 0.2,
        )
    assert max(err.values()) < 1e-6 and diff < 0.01, (err, diff)
    return dict(**cost, **a, USD_error=diff, max_error=max(err.values()))
