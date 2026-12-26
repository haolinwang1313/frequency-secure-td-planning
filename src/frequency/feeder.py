"""Radial LinDistFlow, single-call battery paths and local demand recovery."""

import math
import gurobipy as gp


def inside(t, hours, eco, separate):
    states = ["base"]
    if t % 24 in (17, 18, 19):
        states.append("up")
    if t % 24 in (11, 12, 13):
        states.append("down")
    if not eco and (t % 24 == 18 or hours == 24):
        states += ["ffr", "up_ffr"]
    if separate and "up_ffr" in states:
        states.remove("up_ffr")
    return states


qs = gp.quicksum


def feeder(z):
    c, zv, V, add = z.c, z.var, z.V, z.g.addConstr
    d = c.dx
    n = d.line_capacity_polygon_facets
    poly = [(math.cos(math.pi * (2 * j + 1) / n), math.sin(math.pi * (2 * j + 1) / n)) for j in range(n)]
    ratio = math.cos(math.pi / n)
    root = d.root_bus_id
    # Each branch is oriented from the parent to the child.
    parent = {l.to_bus: l for l in c.dx_lines}
    children = {i: [l.to_bus for l in c.dx_lines if l.from_bus == i] for i in d.buses}

    def path(i):
        return [] if i == root else [i] + path(parent[i].from_bus)

    paths = {i: path(i) for i in d.buses}
    subtree = {i: [j for j in d.buses if i in paths[j]] for i in parent}
    store = {a.bus_id: a for a in c.stor}
    dr = {a.bus_id: a for a in c.dr}
    inv = {a.bus_id: a for a in c.inv}
    for l in c.dx_lines:
        zv("dx", l.line_id, kind="B", cost=l.investment_cost if l.increment else 0)
    for i, a in store.items():
        for key, ub, cost in [
            ("sp", a.power_cap_max_mw, a.power_investment_cost),
            ("se", a.energy_cap_max_mwh, a.energy_investment_cost),
        ]:
            v = zv(key, i, ub=ub, cost=cost)
            if z.storage is not None:
                add(v == z.storage[key, i])
    for i, a in dr.items():
        zv("dc", i, ub=a.max_shift_mw, cost=a.investment_cost)
    for i, a in inv.items():
        zv("ic", i, ub=a.s_cap_max_mva, cost=a.investment_cost)
    cap = qs(V["sp", i] for i in store) + qs(V["dc", i] for i in dr)

    def totals(arr):
        return [sum(arr[i][h] for i in d.buses) for h in range(len(c.weight))]

    demand = totals(d.p_load_profile_mw)
    solar = totals(d.pv_profile_mw)
    pmax = max(4, 1.25 * max(demand))
    qmax = max(2, 1.25 * max(totals(d.q_load_profile_mvar)))
    lo, hi = d.voltage_min_pu**2, d.voltage_max_pu**2
    for t in z.T:
        P = zv("pcc", t, lb=-pmax, ub=pmax)
        zv("qc", t, lb=-qmax, ub=qmax)
        up = zv("du", t, ub=gp.GRB.INFINITY if t % 24 in (17, 18, 19) else 0)
        down = zv("dd", t, ub=gp.GRB.INFINITY if t % 24 in (11, 12, 13) else 0)
        fast = zv("df", t, ub=gp.GRB.INFINITY if (not z.eco and (z.hours == 24 or t % 24 == 18)) else 0)
        # Non-negative service offers imply the weaker base and individual bounds.
        add(P + up + fast <= solar[t] + cap)
        add(-P + down <= demand[t] + cap)
        add(up <= solar[t] + cap)
        add(fast <= solar[t] + cap)
        add(down <= cap)

    def facets(i, p, q, bound):
        l = parent[i]
        scale = ratio * d.line_capacity_safety_factor
        if math.hypot(*bound) <= scale * l.capacity - 1.0e-9:
            return
        limit = scale * (l.capacity + l.increment * V["dx", l.line_id])
        for a, b in poly:
            if abs(a) * bound[0] + abs(b) * bound[1] > scale * l.capacity - 1.0e-9:
                add(a * p + b * q <= limit)

    for sc in c.scenarios:
        s = sc.id
        bounds = {}
        for t in z.T:
            load = {i: d.p_load_profile_mw[i][t] * sc.load[t] for i in d.buses}
            reactive = {i: d.q_load_profile_mvar[i][t] * sc.load[t] for i in d.buses}
            pvmax = {i: d.pv_profile_mw[i][t] * sc.pv[t] for i in d.buses}
            # The independent check tests every facet, including those skipped here.
            for i, group in subtree.items():
                pb = max(sum(load[j] for j in group), sum(pvmax[j] for j in group))
                pb += sum(store[j].power_cap_max_mw for j in group if j in store)
                pb += sum(dr[j].max_shift_mw for j in group if j in dr)
                qb = sum(reactive[j] for j in group) + sum(
                    inv[j].s_cap_max_mva for j in group if j in inv
                )
                bounds[t, i] = pb, qb
            states = inside(t, z.hours, z.eco, z.separate)
            for state in states:
                ix = (s, t, state)
                base = state == "base"
                ref = "up" if state == "up_ffr" and "up" in states else "base"
                fast = state in ("ffr", "up_ffr")
                weight = sc.weight * c.weight[t] if base else 0
                q = zv("q", *ix, lb=-qmax, ub=qmax)
                if base:
                    add(q == V["qc", t])
                injection = {i: 0.0 for i in d.buses}
                qinj = {i: 0.0 for i in d.buses}
                for i in d.buses:
                    if pvmax[i] > 0 or i in inv:
                        pv = zv("pv", *ix, i, ub=pvmax[i])
                        if fast:
                            add(pv == V["pv", s, t, ref, i])
                        injection[i] = pv
                for i in inv:
                    qi = zv("qi", *ix, i, lb=-gp.GRB.INFINITY)
                    qinj[i] = qi
                    # P_pv >= 0, thus negative-P facets are dominated by their mirrors.
                    for a, b in poly:
                        if a >= 0:
                            add(a * injection[i] + b * qi <= ratio * V["ic", i])
                for i, a in store.items():
                    rate = weight * c.economics.dso_storage_throughput_cost_per_mwh
                    ch = zv("ch", *ix, i, cost=rate)
                    dis = zv("dis", *ix, i, cost=rate)
                    y = zv("cm", *ix, i, kind="B")
                    add(ch + dis <= V["sp", i])
                    add(ch <= a.power_cap_max_mw * y)
                    add(dis <= a.power_cap_max_mw * (1 - y))
                    injection[i] = injection[i] + dis - ch
                for i, a in dr.items():
                    rate = weight * c.economics.dso_dr_cost_per_mwh
                    red = zv("red", *ix, i, cost=rate)
                    reb = zv("reb", *ix, i, cost=rate)
                    add(red <= V["dc", i])
                    add(reb <= V["dc", i])
                    injection[i] = injection[i] + red - reb
                    if fast:
                        add(red == V["red", s, t, ref, i])
                        add(reb == V["reb", s, t, ref, i])
                    else:
                        y = zv("rm", *ix, i, kind="B")
                        add(red <= min(load[i], a.max_shift_mw) * y)
                        add(reb <= a.max_shift_mw * (1 - y))
                        if state == "up":
                            add(reb <= V["reb", s, t, "base", i])
                        if state == "down":
                            add(red <= V["red", s, t, "base", i])
                # Explicit power and squared voltage variables for an independent nodal check.
                U = {i: zv("v", *ix, i, lb=lo, ub=hi) for i in d.buses}
                P = {i: zv("pL", *ix, i, lb=-gp.GRB.INFINITY) for i in parent}
                Q = {i: zv("qL", *ix, i, lb=-gp.GRB.INFINITY) for i in parent}
                target = d.root_voltage_target_pu[t]
                add(U[root] == target**2 - 2 * target * d.root_voltage_q_sensitivity_pu_per_mvar[t] * q)
                req = V["pcc", t]
                if state in ("up", "up_ffr"):
                    req = req + V["du", t]
                if state in ("ffr", "up_ffr"):
                    req = req + V["df", t]
                if z.short and state == "up_ffr" and "up" in states:
                    loss = zv("short", s, t)
                    add(loss <= V["df", t])
                    req = req - loss
                if state == "down":
                    req = req - V["dd", t]
                add(qs(P[j] for j in children[root]) + req == 0)
                add(qs(Q[j] for j in children[root]) + q == 0)
                for i, l in parent.items():
                    add(P[i] == qs(P[j] for j in children[i]) + load[i] - injection[i])
                    add(Q[i] == qs(Q[j] for j in children[i]) + reactive[i] - qinj[i])
                    add(U[i] == U[l.from_bus] - 2 * (l.value_1 * P[i] + l.value_2 * Q[i]))
                    facets(i, P[i], Q[i], bounds[t, i])

        for day in z.days:
            for t in day:
                states = inside(t, z.hours, z.eco, z.separate)
                for i, a in store.items():
                    E = V["se", i]
                    soc = zv("soc", s, t, i)
                    start = a.initial_fraction * E if t == day[0] else V["soc", s, t - 1, i]

                    def slope(state):
                        return (
                            a.eta_charge * V["ch", s, t, state, i]
                            - V["dis", s, t, state, i] / a.eta_discharge
                        )

                    add(soc == start + slope("base"))
                    add(soc >= a.soc_min_fraction * E)
                    add(soc <= a.soc_max_fraction * E)
                    if t == day[-1]:
                        add(soc >= a.terminal_min_fraction * E)
                # Retain the original charge headroom screen, then add device trajectories.
                add(
                    qs(a.soc_max_fraction * V["se", i] - V["soc", s, t, i] for i, a in store.items())
                    >= d.reserve_duration_down_hours * V["dd", t] * 0.95
                )
                for i in dr:
                    bal = zv("debt", s, t, i, ub=0 if t == day[-1] else gp.GRB.INFINITY)
                    start = 0 if t == day[0] else V["debt", s, t - 1, i]
                    add(bal == start + V["red", s, t, "base", i] - V["reb", s, t, "base", i])
            for t in day:
                states = inside(t, z.hours, z.eco, z.separate)
                for state in states[1:]:
                    dur = {
                        "up": d.reserve_duration_up_hours,
                        "down": d.reserve_duration_down_hours,
                        "ffr": d.reserve_duration_ffr_hours,
                        "up_ffr": d.reserve_duration_ffr_hours,
                    }[state]
                    for i, a in store.items():
                        E = V["se", i]
                        energy = a.initial_fraction * E if t == day[0] else V["soc", s, t - 1, i]

                        def check(e):
                            add(e >= a.soc_min_fraction * E)
                            add(e <= a.soc_max_fraction * E)

                        def net(h, mode):
                            return (
                                a.eta_charge * V["ch", s, h, mode, i]
                                - V["dis", s, h, mode, i] / a.eta_discharge
                            )

                        energy = energy + dur * net(t, state)
                        check(energy)
                        finish = dur
                        if state == "up_ffr" and "up" in states:
                            finish = d.reserve_duration_up_hours
                            energy = energy + (finish - dur) * net(t, "up")
                            check(energy)
                        energy = energy + (1 - finish) * net(t, "base")
                        check(energy)
                        delta = energy - V["soc", s, t, i]
                        for h in range(t + 1, day[-1] + 1):
                            check(V["soc", s, h, i] + delta)
                        add(V["soc", s, day[-1], i] + delta >= a.terminal_min_fraction * E)
                    if state not in ("up", "down"):
                        continue
                    # FFR leaves the local DR schedule identical to base or the up path.
                    debt = {}
                    for i in dr:
                        prior = 0 if t == day[0] else V["debt", s, t - 1, i]
                        e = prior + dur * (V["red", s, t, state, i] - V["reb", s, t, state, i])
                        add(e >= 0)
                        debt[i] = e + (1 - dur) * (V["red", s, t, "base", i] - V["reb", s, t, "base", i])
                        add(debt[i] >= 0)
                        add(debt[i] <= (day[-1] - t) * V["dc", i])
                    # Future DR is net reduction. Its positive and negative parts implement
                    # non-simultaneous reduction and payback. All other controls stay at base.
                    for h in range(t + 1, day[-1] + 1):
                        changes = {}
                        for i in dr:
                            u = zv(
                                "recover",
                                s,
                                t,
                                state,
                                h,
                                i,
                                lb=-dr[i].max_shift_mw,
                                ub=d.p_load_profile_mw[i][h] * sc.load[h],
                            )
                            add(u >= -V["dc", i])
                            add(u <= V["dc", i])
                            debt[i] = debt[i] + u
                            add(debt[i] >= 0)
                            changes[i] = V["red", s, h, "base", i] - V["reb", s, h, "base", i] - u
                        port = V["pcc", h] - qs(changes.values())
                        add(port >= -pmax)
                        add(port <= pmax)
                        add(port >= -demand[h] - cap)
                        add(port <= solar[h] + cap)
                        flow = {j: qs(changes[i] for i in dr if j in paths[i]) for j in parent}
                        for j in parent:
                            if flow[j].size():
                                facets(
                                    j,
                                    V["pL", s, h, "base", j] + flow[j],
                                    V["qL", s, h, "base", j],
                                    bounds[h, j],
                                )
                            voltage = V["v", s, h, "base", j] - qs(
                                2 * parent[k].value_1 * flow[k] for k in paths[j]
                            )
                            add(voltage >= lo)
                            add(voltage <= hi)
                    for i in dr:
                        add(debt[i] == 0)
