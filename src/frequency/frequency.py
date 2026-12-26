"""Independent event and reserve reconstruction. This file imports no solver."""

from ast import literal_eval
import numpy as np


def verify_events(r, v, c, check):
    T = r["t"]
    units = c.units
    ids = [a.generator_id for a in units]
    mass = {
        a.generator_id: 2
        * c.dyn[int(a.p_max_mw)].inertia_mj_per_mw
        * a.p_max_mw
        / c.nominal_Hz
        for a in units
    }
    events = []
    k = v.get(("k",), 0)
    if not r["eco"]:
        check("grid", -k, k - c.grid_max, abs(k - round(k)))
        if r["small"]:
            check(
                "grid",
                min(abs(k - h) for h in r["grid"]),
                abs(sum(v["sel", h] for h in r["grid"]) - 1),
                abs(k - sum(h * v["sel", h] for h in r["grid"])),
            )
        elif r["joint"]:
            check("grid", abs(k - sum(v["bit", h] * 2**h for h in range(c.grid_max.bit_length()))))
        check(
            "TSO_energy",
            v["tp",] - c.ffr.power_capacity_max_mw,
            v["te",] - c.ffr.energy_capacity_max_mwh,
            c.ffr.sustained_duration_hours * v["tp",] - v["te",],
        )
    for t in T:
        ru = sum(v["ru", t, h] for h in ids)
        rd = sum(v["rd", t, h] for h in ids)
        # Check reserves independently of the planning model.
        eligible = v["du", t] + (v["df", t] if r["credit"] else 0.0)
        check(
            "normal_reserve",
            c.tx.reserve_up_requirement_mw[t] - ru - eligible,
            c.tx.reserve_down_requirement_mw[t] - rd - v["dd", t],
        )
        for i in ids:
            avail = sum(v["ru", t, h] for h in ids if h != i) + v["du", t]
            M = c.grid_step * k + sum(mass[h] * v["u", t, h] for h in ids if h != i)
            L = v["p", t, i]
            if r["role"] != "ECO":
                check("post_reserve", c.tx.reserve_up_requirement_mw[t] - ru + v["ru", t, i] - eligible)
            if r["eco"]:
                P, F, D = min(L, avail), 0.0, 0.0
            else:
                P, F, D = v["pri", t, i], v["tcall", t, i], v["dcall", t, i]
                check(
                    "response",
                    P - avail,
                    F - v["tp",] * c.ffr.availability_profile[t],
                    D - v["df", t],
                    P + D + F - L,
                    F * c.ffr.sustained_duration_hours - v["te",],
                )
                check("sustained", L - P - F - D - 30)
            events.append((t, i, L, P, D, F, M, avail))
    a = np.asarray(events)
    t, i, L, P, D, F, M, avail = a.T
    assert M.min() > 0
    fast = D + F

    # Mean response in each step by integrating the two ramp segments separately.
    def mean(start, duration):
        left = min(start, duration)
        right = min(start + 0.25, duration)
        return (
            (right - left) * (right + left) / (2 * duration) + max(0, start + 0.25 - max(start, duration))
        ) / 0.25

    y = np.zeros(len(a))
    disc = []
    for step in range(80):
        x = step / 4
        forcing = L - P * mean(x, 10) - fast * mean(x, 0.5)
        y = ((4 * M - 75) * y + forcing) / (4 * M + 75)
        disc.append(y.copy())
    disc = np.column_stack(disc)
    held = (L - P - fast) / 150
    if not r["eco"]:
        check("discrete", -disc.min(), disc.max() - 0.5, 4 * disc[:, 0].max() - 0.25)
    # Check every grid-point escape pair and its actual added row.
    if not r["joint"] and r["method"] == "outer" and not r["eco"]:
        free = max(a.p_max_mw for a in units)
        for raw in r["block_keys"]:
            idx, point, step = literal_eval(raw)
            left = v["lt", point]
            right = v["gt", point]
            check(
                "conditional_logic",
                k - point + 1 - (1 - left) * (c.grid_max + 1),
                point + 1 - k - (1 - right) * (c.grid_max + 1),
            )
            trial = M[idx] + c.grid_step * (point - k)
            test = deriv = 0.0
            for h in range(step + 1):
                u = h * 0.25
                x = mean(u, 10)
                f = mean(u, 0.5)
                den = 4 * trial + 75
                test += (L[idx] - x * P[idx] - f * fast[idx] - 150 * test) / den
                deriv += (1 - 150 * deriv) / den
            lim = 0.0625 if step == 0 else 0.5
            check("conditional_row", test - lim - free * deriv * (left + right))
    # Check every saved explicit state and every binary product.
    for j, (h, b, *_) in enumerate(events):
        if ("y", h, b, 1) not in v:
            continue
        if r["small"]:
            bits = [v["sel", idx] for idx in r["grid"]]
        else:
            bits = [v["bit", idx] for idx in range(c.grid_max.bit_length())]
        bits += [
            v["u", h, g] for g in ids if g != b and r["joint"] and (not r["small"] or g in (12, 13, 14))
        ]
        for l in range(1, 81):
            ys = v["y", h, b, l]
            check("state_block", abs(ys - disc[j, l - 1]))
            for index, status in enumerate(bits):
                check("product", abs(ys * status - v["mul", h, b, l, index]))
    # RK4 at 2.5 ms over the same 20 s. Thresholds interpreted in physical units.
    dt = 0.0025
    y = np.zeros(len(a))
    peak = y.copy()
    dif = 0.0
    for j in range(8000):

        def fun(time, value):
            return (L - P * min(time / 10, 1.0) - fast * min(time / 0.5, 1.0) - 150 * value) / M

        tau = j * dt
        a1 = fun(tau, y)
        a2 = fun(tau + dt / 2, y + a1 * dt / 2)
        a3 = fun(tau + dt / 2, y + a2 * dt / 2)
        a4 = fun(tau + dt, y + a3 * dt)
        y += dt * (a1 + 2 * (a2 + a3) + a4) / 6
        peak = np.maximum(peak, y)
        if j == 99:
            rate = y * 4
        if j % 100 == 99:
            dif = max(dif, float(np.max(abs(y - disc[:, j // 100]))))
    # Exact continuous maxima on each affine forcing segment, including interior peaks.
    exact = np.zeros_like(y)
    high = exact.copy()
    for x, w, slope in [(0, 0.5, P / 10 + 2 * fast), (0.5, 9.5, P / 10), (10, 10, np.zeros_like(P))]:
        force = L - P * min(x / 10, 1) - fast * min(x * 2, 1)
        tau = M / 150

        def sample(h):
            return (
                exact
                + (force / 150 - exact + slope * tau / 150) * (-np.expm1(-h / tau))
                - slope * h / 150
            )

        div = np.divide(force - 150 * exact, tau * slope, out=np.zeros_like(y), where=slope > 0)
        high = np.maximum(high, sample(np.minimum(w, tau * np.log1p(np.maximum(div, 0)))))
        exact = sample(w)
        high = np.maximum(high, exact)
    check("RK4_end", abs(exact - y).max())
    fails = (rate > 0.2500001) | (high > 0.5000001) | (held > 0.2000001)
    pos = L > 1e-8
    score = np.maximum.reduce([rate / 0.25, high / 0.5, held / 0.20])
    j = int(score.argmax())
    if not r.get("scuc"):
        check(
            "metadata",
            abs(r["M_add"] - k * c.grid_step),
            abs(disc.max() - r["peak_disc"]),
            abs(4 * disc[:, 0].max() - r["rocof_disc"]),
        )
    d = disc.copy() - 0.50
    d[:, 0] = disc[:, 0] - 0.0625
    idx, step = np.unravel_index(d.argmax(), d.shape)
    if not r.get("scuc"):
        q = events.index(next(e for e in events if e[:2] == (r["worst_t"], r["worst_g"])))
        check(
            "metadata",
            abs(d[q, r["worst_step"] - 1] - d.max()),
            abs(L[q] - r["loss"]),
            abs(P[q] - r["primary"]),
            abs(fast[q] - r["fast"]),
            abs(M[q] - r["post_M"]),
        )
    return dict(
        disc_t=int(t[idx]),
        disc_g=int(i[idx]),
        disc_L=L[idx],
        disc_P=P[idx],
        disc_F=fast[idx],
        disc_M=M[idx],
        disc_step=int(step) + 1,
        disc_over=d.max(),
        disc_violations=int((d.max(1) > 1e-7).sum()),
        continuous_F=fast[j],
        n=len(a),
        pct_all=100 * fails.mean(),
        pct_positive=100 * fails[pos].mean(),
        positive=int(pos.sum()),
        rk_fail=int(fails.sum()),
        rk_pos_fail=int((fails & pos).sum()),
        rk_rate_fail=int(sum(rate > 0.2500001)),
        rk_nadir_fail=int(sum(high > 0.5000001)),
        rk_eq_fail=int(sum(held > 0.2000001)),
        max_rate=max(rate),
        max_drop=max(high),
        max_held=max(held),
        max_20s=max(y),
        max_discrete_vs_RK4=dif,
        RK4_sampling_peak_error=max(abs(high - peak)),
        worst_t=int(t[j]),
        worst_g=int(i[j]),
        L=L[j],
        P=P[j],
        D=D[j],
        F=F[j],
        M=M[j],
        rate=rate[j],
        drop=high[j],
        eq=held[j],
        roi_t=int(t[rate.argmax()]),
        roi_g=int(i[rate.argmax()]),
        min_M=min(M),
        max_L_over_M=max(L / M),
        P_plus_F_violation=max(0, float((P + fast - L).max())),
    )
