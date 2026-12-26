"""Planning vector to retirement bounds. The screen and time histories have different meanings."""

import numpy as np
from .data import config, vector, job

C = config()
U = C.units
ids = [a.generator_id for a in U]


def attr(k):
    return np.array([getattr(a, k) for a in U], float)


pm = attr("p_max_mw")
ramp = attr("ramp_up_mw_per_hour") / 3600
mass = attr("inertia_constant_s") * pm / 25


def event(r, v, t, j):
    def vals(k):
        return np.array([v[k, t, i] for i in ids])

    u = vals("u").round()
    u[j] = 0
    i = ids[j]
    p = vals("p")
    up = vals("ru").clip(0) * u
    L = max(0, p[j])
    P = max(0, v["pri", t, i])
    F = max(0, v["tcall", t, i] + v["dcall", t, i])
    head = u * np.maximum(0, pm - p)
    du = max(0, v["du", t])
    den = up.sum() + du
    M = r["M_add"] + u @ mass
    frac = min(1.0, P / max(den, 1.0e-10))
    primary = up * frac
    flex = du * frac
    assert abs(primary.sum() + flex - P) < 1e-6 and max(primary - head) < 1e-6
    a = dict(
        plan=r["name"],
        sha256=r["sha256"],
        t=t,
        g=i,
        bus=U[j].bus_id,
        L=L,
        P=P,
        F=F,
        M=M,
        flex=flex,
        online=int(sum(u)),
        free_head=sum(head - primary),
        offline_CT_MW=sum(
            pm[k]
            for k in range(len(U))
            if k != j and not u[k] and U[k].technology == "oil_combustion_turbine"
        ),
    )
    for start in (0, 10, 60, 300):
        free = np.minimum(head, u * ramp * (900 - start))
        bonus = np.minimum(np.maximum(head - free, 0), up)
        a["optimistic_" + str(start)] = max(0, L - 30 - free.sum() - min(du + bonus.sum(), P))
    for sec in (300, 900, 1800):
        spare = np.minimum(head - primary, u * ramp * (sec - 10)).clip(0)
        a["head_only_" + str(sec)] = max(0, L - P - 30 - spare.sum())
        spare = np.minimum(spare, (u * ramp * sec - primary).clip(0))
        a["signed_" + str(sec)] = L - P - 30 - spare.sum()
        a["gap_" + str(sec)] = max(0, a["signed_" + str(sec)])
    a["primary_only"] = max(0, L - P - 30)
    return a, u, p, head, primary


def all_events():
    return [
        event(r, v, t, j)[0]
        for p in ("FS-D", "J-FS-D")
        for r, v in [vector(job(p))]
        for t in r["t"]
        for j in range(32)
    ]


def choose(rows):
    selected = []
    counts = []
    for n in [job("FS-D"), job("J-FS-D")]:
        rr = [a for a in rows if a["plan"] == n]
        assert len(rr) == 1536
        pos = [a for a in rr if a["L"] > 1e-8]
        ff = [a for a in pos if a["F"] > 1e-7 and a["flex"] < 1e-8]
        for k in [
            "primary_only",
            "optimistic_0",
            "optimistic_10",
            "optimistic_60",
            "optimistic_300",
            "head_only_900",
            "gap_300",
            "gap_900",
            "gap_1800",
        ]:
            worst = max(pos, key=lambda a: a[k])
            num = sum(a[k] > 1e-7 for a in pos)
            counts.append(
                dict(
                    plan=n,
                    sha256=worst["sha256"],
                    rule=k,
                    pairs=len(rr),
                    positive=len(pos),
                    short=num,
                    all_pct=100 * num / len(rr),
                    positive_pct=100 * num / len(pos),
                    peak=worst[k],
                    t=worst["t"],
                    g=worst["g"],
                )
            )
        worst = max(pos, key=lambda a: a["gap_900"])
        edge = min(ff, key=lambda a: abs(a["signed_900"]))
        free = max((a for a in ff if a["signed_900"] < -1e-6 and a != edge), key=lambda a: a["F"])
        for k, a in [("worst", worst), ("near", edge), ("clear", free)]:
            selected.append(dict(kind=k, **a))
    return counts, selected


B = np.zeros((24, 32))
for j, a in enumerate(U):
    B[a.bus_id - 1, j] = 1.0
A = np.zeros((len(C.tx_lines), 24))
for i, l in enumerate(C.tx_lines):
    A[i, l.from_bus - 1] = 1.0
    A[i, l.to_bus - 1] = -1.0
bc = np.array([l.value_1 for l in C.tx_lines])
H = bc[:, None] * A @ np.linalg.pinv(A.T @ (bc[:, None] * A))


def net(r, v, t, j):
    a, u, p, head, pri = event(r, v, t, j)
    load = np.array([C.tx.load_profile_mw[i][t] for i in range(1, 25)])
    share = load / load.sum()
    flow = np.array([v["flow", t, l.line_id] for l in C.tx_lines])
    cap = np.array([l.capacity + l.increment * v["tx", l.line_id] for l in C.tx_lines])
    assert abs(a["flex"]) < 1e-7 and v["dcall", t, ids[j]] < 1e-7
    return a, u, head - pri, pri, share, flow, cap


from math import exp, log

END = 4200


def initial(a, r, v):
    t = a["t"]
    j = ids.index(a["g"])
    a, u, h, pri, w, f, cap = net(r, v, t, j)
    G = H @ (B - w[:, None])
    first = f - G[:, j] * a["L"]
    after = first + G @ pri
    return min((cap - abs(first)).min(), (cap - abs(after)).min())


def choices():
    rows = all_events()
    chosen = choose(rows)[1]
    for n in [job("FS-D"), job("J-FS-D")]:
        r, v = vector(n)
        optimistic = max((a for a in rows if a["plan"] == n), key=lambda a: a["optimistic_0"])
        if not any(
            x["plan"] == n and x["t"] == optimistic["t"] and x["g"] == optimistic["g"] for x in chosen
        ):
            chosen.append(dict(kind="old_rule_max", **optimistic))
        feasible = [
            a
            for a in rows
            if a["plan"] == n
            and a["F"] > 1e-7
            and a["flex"] < 1e-7
            and v["dcall", a["t"], a["g"]] < 1e-7
            and initial(a, r, v) >= -1e-7
        ]
        for kind, a in zip(
            ["worst", "near", "clear"],
            [
                max(feasible, key=lambda a: a["gap_900"]),
                min(feasible, key=lambda a: abs(a["signed_900"])),
                max((a for a in feasible if a["signed_900"] < -1e-6), key=lambda a: a["F"]),
            ],
        ):
            if not any(x["plan"] == n and x["t"] == a["t"] and x["g"] == a["g"] for x in chosen):
                chosen.append(dict(kind="dc_" + kind, **a))
    return chosen


def allocation(e, r, v, start):
    t = e["t"]
    j = ids.index(e["g"])
    a, u, h, pri, w, f, cap = net(r, v, t, j)
    G = H @ (B - w[:, None])
    first = f - G[:, j] * a["L"]
    after = first + G @ pri
    valid = initial(e, r, v) >= -1e-7

    def line(y):
        return after + G @ y

    # No positive increment may increase an inherited overload.
    def allowed(y, d):
        flow = line(y)
        change = G @ d
        ii = abs(change) > 1e-10
        room = cap[ii] - np.sign(change[ii]) * flow[ii]
        return max(
            0,
            min(1.0, (a["F"] - sum(y)) / max(1e-12, sum(d)), np.min(room / abs(change[ii]), initial=1.0)),
        )

    x = np.zeros(32)
    gt = np.zeros(32)
    on = np.zeros(32)
    rec = []

    def record(s):
        rec.append([s, *x, *gt])

    for s in [0, 0.5, 10]:
        record(s)
    unlock = np.divide(pri, ramp, out=np.zeros(32), where=ramp > 0)
    times = sorted(set(range(20, END + 1, 10)) | {float(z) for z in unlock if 10 < z < END})
    for s in times:
        elapsed = s - rec[-1][0]
        # Online ramp allowance is released only after the primary ramp.
        dx = np.minimum(np.minimum(h - x, ramp * elapsed * u), u * ramp * s - pri - x).clip(0)
        dg = np.minimum(pm * on - gt, ramp * elapsed * on).clip(0)
        alpha = allowed(x + gt, dx + dg)
        x += alpha * dx
        gt += alpha * dg
        if alpha < 1 and sum(x + gt) < a["F"] - 1e-7:
            for k in np.flatnonzero(dx + dg):
                d = np.zeros(32)
                d[k] = (dx[k] + dg[k]) * (1 - alpha)
                y = allowed(x + gt, d) * d[k]
                if on[k]:
                    gt[k] += y
                else:
                    x[k] += y
        record(s)
        if s == 600 and start:
            for k, b in enumerate(U):
                if (
                    k == j
                    or b.technology != "oil_combustion_turbine"
                    or u[k]
                    or t % 24 == 0
                    or v["u", t - 1, ids[k]] > 0.5
                ):
                    continue
                assert b.min_down_hours <= 1 and b.min_up_hours <= 1
                d = np.zeros(32)
                d[k] = b.p_min_mw
                if allowed(x + gt, d) >= 1 - 1e-10:
                    gt += d
                    on[k] = 1
            if on.sum():
                record(s)
    data = np.array(rec)
    s = data[:, 0]
    x = data[:, 1:33]
    gt = data[:, 33:]
    op = np.minimum(s[:, None] / 10, 1) * pri
    inject = (op + x + gt) @ B.T - a["L"] * B[:, j]
    inject -= inject.sum(axis=1)[:, None] * w
    # Independent reduced nodal solve, including the initial fault and both sides of jumps.
    Y = A.T @ (bc[:, None] * A)
    theta = np.linalg.solve(Y[1:, 1:], inject[:, 1:].T).T
    delta = (theta @ A[:, 1:].T) * bc
    flows = f + delta
    err = max(
        abs(delta @ A - inject).max(),
        abs(delta - inject @ H.T).max(),
        (x + op - u * np.maximum(0, pm - np.array([v["p", t, i] for i in ids]))).max(),
        (np.diff(x, axis=0) - np.diff(s)[:, None] * u * ramp).max(),
        (x - np.maximum(0, s[:, None] * u * ramp - pri)).max(),
        (gt - pm * on).max(),
        (np.diff(gt, axis=0)[np.diff(s) > 0] - np.diff(s)[np.diff(s) > 0, None] * ramp).max(),
        abs(x[:, j] + gt[:, j] + op[:, j]).max(),
    )
    assert err < 1e-6 and (np.max(abs(flows) - cap) < 1e-6) == valid
    rid = e["plan"] + "_" + e["kind"] + "_" + ("CT" if start else "online")
    loc = np.unravel_index((cap - abs(flows)).argmin(), flows.shape)
    row = dict(
        case=rid,
        plan=e["plan"],
        kind=e["kind"],
        t=t,
        g=e["g"],
        CT_test=start,
        CT_units=int(sum(on)),
        DC_ok=bool(valid),
        min_line_MW=(cap - abs(flows)).min(),
        line=C.tx_lines[loc[1]].line_id,
        second=s[loc[0]],
        max_error=err,
    )
    return (
        row,
        s,
        x.sum(axis=1),
        gt.sum(axis=1),
        (cap - abs(flows)).min(axis=1),
        [
            dict(
                case=rid,
                g=i,
                u=u[k],
                p=v["p", t, i],
                P=pri[k],
                remaining=h[k],
                ramp_MW_h=ramp[k] * 3600,
                CT=on[k],
                **{
                    f"add_{int(b)}": (x + gt)[np.where(s == b)[0][-1], k]
                    for b in (300, 600, 900, 1800, END)
                },
            )
            for k, i in enumerate(ids)
        ],
    )


def area(a, b, h):
    if max(a, b) <= 0:
        return 0.0
    if min(a, b) >= 0:
        return h * (a + b) / 2
    return h * max(a, b) ** 2 / (2 * abs(a - b))


def simulate(e, r, allocation, T, limited):
    row, s, x, gt, room, _ = allocation
    F = e["F"]
    L = e["L"]
    P = e["P"]
    M = e["M"]
    # Startup sensitivity credits injection only, no inertia bonus.
    offer = np.maximum(0, F * np.minimum(s / 0.5, 1) - x - gt)
    budget = r["TSO_MWh"] * 3600
    energy = np.cumsum(np.r_[0, np.diff(s) * (offer[:-1] + offer[1:]) / 2])
    req = energy[np.searchsorted(s, T)]
    cut = T
    if limited and req > budget + 1e-6:
        i = np.where(energy > budget)[0][0] - 1
        slope = (offer[i + 1] - offer[i]) / (s[i + 1] - s[i])
        rem = budget - energy[i]
        h = 2 * rem / (offer[i] + np.sqrt(max(0, offer[i] ** 2 + 2 * slope * rem)))
        cut = s[i] + h
        s, x, gt, room, offer = [
            np.insert(y, i + 1, y[i] + h / (s[i + 1] - s[i]) * (y[i + 1] - y[i]))
            for y in (s, x, gt, room, offer)
        ]
    ix = np.where(s == cut)[0][0]
    tau = M / 150
    drop = 0.0
    need = peak = rate = pre = rate250 = 0.0
    tp = cut
    logrows = []

    def point(k, fast, side):
        logrows.append(
            dict(
                case=row["case"],
                T=T,
                budget_limited=limited,
                sec=s[k],
                side=side,
                primary=P * min(s[k] / 10, 1),
                FFR=fast,
                secondary=x[k],
                CT=gt[k],
                DC_margin=room[k],
                delta_Hz=drop,
                missing_MW=max(0, L - P * min(s[k] / 10, 1) - x[k] - gt[k] - fast - 30),
            )
        )

    for i, dt in enumerate(np.diff(s)):
        if i == ix:
            pre = peak = drop
            point(i, offer[i], "before")
        f0, f1 = offer[i : i + 2] if i < ix else (0, 0)
        point(i, f0, "right")
        if dt == 0:
            continue
        a = L - P * min(s[i] / 10, 1) - x[i] - gt[i] - f0
        b = L - P * min(s[i + 1] / 10, 1) - x[i + 1] - gt[i + 1] - f1
        slope = (b - a) / dt
        offset = (a - slope * tau) / 150
        coef = drop - offset

        def state(d):
            return offset + slope * d / 150 + coef * exp(-d / tau)

        if i >= ix:
            need += area(a - 30, b - 30, dt) / 3600
            rate = max(rate, (a - 150 * drop) / M)
            if i == ix:
                rate250 = (state(0.25) - drop) / 0.25 if dt >= 0.25 else None
            ratio = slope * tau / (150 * coef) if coef else -1
            for d in [dt] + ([-tau * log(ratio)] if 0 < ratio < 1 and -tau * log(ratio) < dt else []):
                if state(d) > peak:
                    peak = state(d)
                    tp = s[i] + d
        drop = state(dt)
    point(-1, 0, "end")
    tail = (L - P - x[-1] - gt[-1]) / 150
    result = dict(
        **row,
        T=T,
        budget_limited=limited,
        cut_s=cut,
        F_before=offer[ix],
        online_at_cut=x[ix],
        CT_at_cut=gt[ix],
        requested_MWh=req / 3600,
        FFR_MWh=min(req, budget) / 3600 if limited else req / 3600,
        bank_MWh=budget / 3600,
        extra_MWh=max(0, req - budget) / 3600,
        pre_Hz=pre,
        dip=bool(peak - pre > 1e-7),
        peak_Hz=peak,
        time_s=tp,
        rate=rate,
        first250=rate250,
        held_Hz=tail,
        missing_MW=max(0, L - P - x[ix] - gt[ix] - 30),
        missing_MWh=need,
        tail_MW=max(0, 150 * tail - 30),
        at_end_Hz=drop,
    )
    return result, logrows
