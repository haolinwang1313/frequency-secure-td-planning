"""Offline N-1 table compiled solely from pre-trip schedules, then closed-loop playback."""

import numpy as np
import math
from .data import config, vector

LAGS = {
    "oil_combustion_turbine": (0.15, 0.5),
    "nuclear": (0.3, 1.5),
    "hydro": (0.3, 2.0),
    "oil_steam": (0.25, 1.0),
    "coal_steam": (0.25, 1.0),
}
MODES = {"0ms": 0.0, "100ms": 0.1, "threshold": -1.0}
TOL = 1.0e-7


def all_caps(up, gain, remaining):
    # Every governor follows its full droop until the common power budget binds.
    # Solve sum min(up_i, gain_i*x) = remaining at sorted breakpoints, not by replay.
    if up.sum() <= remaining:
        return up.copy()
    residual = remaining
    slope = gain.sum()
    for j in np.argsort(up / gain):
        if slope <= 0:
            break
        limit = max(residual / slope, 0.0)
        if limit <= up[j] / gain[j] + 1.0e-13:
            return np.minimum(up, limit * gain)
        residual -= up[j]
        slope -= gain[j]
    raise ValueError("droop allocation")


def compile_table(name):
    r, v = vector(name)
    c = config(r["scenario"])
    assert name.endswith("FS-D") and r["stage"] == 8 and not r["credit"]
    units = c.units
    lim = np.array([a.p_max_mw for a in units])
    gain = lim / (0.05 * 50)
    valid = np.array([a.primary_reserve_eligible and a.technology in LAGS for a in units])
    mass = np.array([2 * a.inertia_constant_s * a.p_max_mw / 50 for a in units])
    output = []
    for t in r["t"]:
        on = np.array([round(v["u", t, a.generator_id]) for a in units])
        dispatch = np.array([v["p", t, a.generator_id] for a in units]).clip(0)
        reserve = np.array([v["ru", t, a.generator_id] for a in units]).clip(0)
        qualified = np.minimum(reserve, np.maximum(lim * on - dispatch, 0.0)) * valid * on
        for j, a in enumerate(units):
            i = a.generator_id
            up = qualified.copy()
            up[j] = 0
            L = dispatch[j]
            M = mass @ on - mass[j] * on[j] + r["M_add"]
            du = max(0.0, v["du", t])
            df = max(0.0, v["df", t])
            p0 = max(0.0, v["pri", t, i])
            f0 = max(0.0, v["tcall", t, i] + v["dcall", t, i])
            assert p0 + f0 <= L + 1.0e-6 and p0 <= up.sum() + du + 1.0e-6
            # This mapping uses neither realised loss nor simulated frequency.
            for rule in ("award", "table"):
                F = min(L, f0) if rule == "award" else min(L, r["TSO_MW"] + df)
                tf = min(F, max(0.0, v["tcall", t, i]) if rule == "award" else r["TSO_MW"])
                rem = max(0.0, L - F)
                P = min(p0, rem, up.sum() + du)
                scale = P / max(up.sum() + du, 1.0e-12)
                for scheme in ("scale", "all"):
                    flex = scale * du
                    caps = scale * up if scheme == "scale" else all_caps(up, gain, max(0.0, rem - flex))
                    slow = caps.sum() + flex
                    # Strict floating-point feasibility in both equivalent checks. Remove only
                    # the summation roundoff from the largest cap before sealing the table.
                    if slow > rem or slow + F > L:
                        excess = max(slow - rem, slow + F - L) + 64 * np.spacing(max(1.0, L))
                        biggest = int(np.argmax(caps))
                        if caps[biggest] >= flex:
                            caps[biggest] = max(0.0, caps[biggest] - excess)
                        else:
                            flex = max(0.0, flex - excess)
                        slow = caps.sum() + flex
                    assert (
                        slow <= L - F
                        and slow + F <= L
                        and F - tf <= df + 1.0e-7
                        and (caps <= up + 1.0e-7).all()
                        and caps[j] == 0
                    )
                    output.append(
                        dict(
                            plan=name,
                            t=t,
                            g=i,
                            rule=rule,
                            scheme=scheme,
                            L=L,
                            M=M,
                            F=F,
                            TSO=tf,
                            DSO=F - tf,
                            P=slow,
                            flex=flex,
                            P0=p0,
                            F0=f0,
                            govenabled_MW=sum(up),
                            **{f"cap_{b.generator_id}": caps[h] for h, b in enumerate(units)},
                        )
                    )
    return output


def play(L, M, F, flex, cap, gain, tg, tt, delay, h, damping=150):
    if L <= 1.0e-8:
        return 0.0, 0.0, -0.2 * damping, 0.0, -1.0, 0.0, 0.0
    n = len(cap)
    a = np.zeros(n)
    b = np.zeros(n)
    eg = np.exp(-h / tg)
    et = np.exp(-h / tt)
    cross = tg / (tg - tt) * (eg - et)
    rho = math.exp(-h * damping / M)
    trigger = delay if delay >= 0 else 1.0e6
    y = peak = rate = maxTotal = 0.0
    maxover = 0.0
    for j in range(round(60 / h)):
        t = j * h
        slow = flex * min(1.0, (t + h / 2) / 10)
        for i in range(n):
            cmd = min(cap[i], max(0.0, y - 0.02) * gain[i])
            new = cmd + (b[i] - cmd) * et[i] + (a[i] - cmd) * cross[i]
            a[i] = cmd + (a[i] - cmd) * eg[i]
            slow += (b[i] + new) / 2
            b[i] = new
            maxover = max(maxover, new - cap[i])
        fast = F * min(1.0, max(0.0, 2 * (t + h / 2 - trigger)))
        maxTotal = max(maxTotal, slow + fast)
        prev = y
        y = rho * y + (1 - rho) * (L - slow - fast) / damping
        if trigger > 1.0e5 and y >= 0.05:
            trigger = t + h * (0.05 - prev) / (y - prev)
        peak = max(peak, y)
        if j + 1 == round(0.25 / h):
            rate = 4 * y
    actual = F if trigger < 1.0e5 else 0.0
    gap = L - actual - flex - 0.2 * damping
    for i in range(n):
        gap -= min(cap[i], 0.18 * gain[i])
    return rate, peak, gap, y, trigger if trigger < 1.0e5 else -1.0, maxTotal - L, maxover
