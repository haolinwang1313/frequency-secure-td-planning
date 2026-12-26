"""Reconstruct all feeder states from net nodal consumption, not model expressions."""

import numpy as np


def distribution(r, v, c, check, cost):
    d = c.dx
    stations = {a.bus_id: a for a in c.stor}
    loads = {a.bus_id: a for a in c.dr}
    inv = {a.bus_id: a for a in c.inv}
    buses = d.buses
    nonroot = [i for i in buses if i != d.root_bus_id]
    assert buses == list(range(len(buses))) and len(nonroot) == len(c.dx_lines)
    A = np.zeros((len(buses), len(c.dx_lines)))
    for j, l in enumerate(c.dx_lines):
        A[l.to_bus, j] = 1
        A[l.from_bus, j] = -1
        if l.increment > 0:
            cost["dx_line"] += v["dx", l.line_id] * l.investment_cost
    downstream = np.linalg.inv(A[nonroot])
    R = np.array([a.value_1 for a in c.dx_lines])
    X = np.array([a.value_2 for a in c.dx_lines])
    caps = np.array([a.capacity + a.increment * v["dx", a.line_id] for a in c.dx_lines])
    theta = np.pi * (1 + 2 * np.arange(d.line_capacity_polygon_facets)) / d.line_capacity_polygon_facets
    normals = np.array([np.cos(theta), np.sin(theta)]).T / np.cos(np.pi / len(theta))
    for i, a in stations.items():
        check("investment", v["sp", i] - a.power_cap_max_mw, v["se", i] - a.energy_cap_max_mwh)
        cost["storage_P"] += v["sp", i] * a.power_investment_cost
        cost["storage_E"] += v["se", i] * a.energy_investment_cost
    for i, a in loads.items():
        check("investment", v["dc", i] - a.max_shift_mw)
        cost["DR_cap"] += v["dc", i] * a.investment_cost
    for i, a in inv.items():
        check("investment", v["ic", i] - a.s_cap_max_mva)
        cost["inverter"] += v["ic", i] * a.investment_cost
    solar = np.array(list(d.pv_profile_mw.values())).sum(axis=0)
    demand = np.array(list(d.p_load_profile_mw.values())).sum(axis=0)
    cap = sum(v["sp", i] for i in stations) + sum(v["dc", i] for i in loads)
    pmax = max(4, 1.25 * max(demand))
    qmax = max(2, 1.25 * np.array(list(d.q_load_profile_mvar.values())).sum(axis=0).max())
    activations = {}
    for t in r["t"]:
        up, down, fast, p, q = (v[k, t] for k in ("du", "dd", "df", "pcc", "qc"))
        states = ["base"]
        if t % 24 in d.activation_time_windows.up:
            states.append("up")
        if t % 24 in d.activation_time_windows.down:
            states.append("down")
        if not r["eco"] and (t % 24 in d.activation_time_windows.ffr or r["hours"] == 24):
            states += ["ffr", "up_ffr"]
        activations[t] = states
        if "up" not in states:
            check("window", abs(up))
        if "down" not in states:
            check("window", abs(down))
        if "ffr" not in states or r["role"] == "No feeder FFR":
            check("window", abs(fast))
        if r["role"] == "FS-T":
            check("zero_offer", abs(up), abs(down), abs(fast))
        check(
            "PCC",
            abs(p) - pmax,
            abs(q) - qmax,
            p - solar[t] - cap,
            -p - demand[t] - cap,
            up - solar[t] - cap,
            down - cap,
            fast - solar[t] - cap,
            p + up - solar[t] - cap,
            p + up + fast - solar[t] - cap,
            -p + down - demand[t] - cap,
        )

    stats = dict(
        network_states=0,
        recovery_hours=0,
        nonbase_recovery_hours=0,
        max_recovery_delta_MW=0.0,
        min_line_margin=np.inf,
        min_voltage_margin=np.inf,
        down_device_paths=0,
        recovery_voltage_margin=np.inf,
        recovery_line_margin=np.inf,
        max_DR_debt=0.0,
        max_recovery_rebound_MW=0.0,
    )
    for sc in c.scenarios:
        s = sc.id

        def net(h, mode, i):
            return v["red", s, h, mode, i] - v["reb", s, h, mode, i]

        def slope(h, mode, i):
            a = stations[i]
            return a.eta_charge * v["ch", s, h, mode, i] - v["dis", s, h, mode, i] / a.eta_discharge

        def flow(h, mode, new_dr=None):
            # Solve nodal equations by the reduced incidence inverse and voltage equations by its transpose.
            phys = mode if new_dr is None else "base"
            ix = (s, h, phys)
            p = np.asarray(
                [d.p_load_profile_mw[i][h] * sc.load[h] - v.get(("pv", *ix, i), 0) for i in buses]
            )
            q = np.asarray([d.q_load_profile_mvar[i][h] * sc.load[h] for i in buses])
            for i in stations:
                p[i] += v["ch", *ix, i] - v["dis", *ix, i]
            for i in inv:
                q[i] -= v["qi", *ix, i]
            for i in loads:
                p[i] -= net(h, phys, i) if new_dr is None else new_dr[i]
            port = v["pcc", h]
            if mode in ("up", "up_ffr"):
                port += v["du", h]
            if mode in ("ffr", "up_ffr"):
                port += v["df", h]
            if mode == "down":
                port -= v["dd", h]
            if new_dr is not None:
                delta = sum(new_dr[i] - net(h, "base", i) for i in loads)
                port += delta
                stats["recovery_hours"] += 1
                stats["max_recovery_delta_MW"] = max(stats["max_recovery_delta_MW"], abs(delta))
                stats["nonbase_recovery_hours"] += int(
                    any(abs(new_dr[i] - net(h, "base", i)) > 1e-7 for i in loads)
                )
                check("payback_PCC", abs(port) - pmax, port - solar[h] - cap, -port - demand[h] - cap)
            fp = downstream @ p[nonroot]
            fq = downstream @ q[nonroot]
            reactive = v["q", *ix]
            check("pcc_balance", abs(port + p.sum()), abs(reactive + q.sum()), abs(reactive) - qmax)
            if phys == "base":
                check("pcc_balance", abs(reactive - v["qc", h]))
            target = d.root_voltage_target_pu[h]
            voltage = np.full(
                len(buses),
                target**2 - 2 * target * reactive * d.root_voltage_q_sensitivity_pu_per_mvar[h],
            )
            voltage[nonroot] -= 2 * downstream.T @ (R * fp + X * fq)
            vm = min(
                np.sqrt(max(min(voltage), 0)) - d.voltage_min_pu, d.voltage_max_pu - np.sqrt(max(voltage))
            )
            line = np.min(caps * d.line_capacity_safety_factor - (normals @ np.stack([fp, fq])).max(0))
            stats["min_line_margin"] = min(line, stats["min_line_margin"])
            stats["min_voltage_margin"] = min(vm, stats["min_voltage_margin"])
            if new_dr is None:
                stats["network_states"] += 1
                check("line", -line)
                check("voltage", -vm)
                check(
                    "LinDistFlow",
                    max(abs(v["pL", *ix, l.to_bus] - fp[j]) for j, l in enumerate(c.dx_lines)),
                    max(abs(v["qL", *ix, l.to_bus] - fq[j]) for j, l in enumerate(c.dx_lines)),
                    max(abs(v["v", *ix, i] - voltage[i]) for i in buses),
                )
            else:
                stats["recovery_voltage_margin"] = min(stats["recovery_voltage_margin"], vm)
                stats["recovery_line_margin"] = min(stats["recovery_line_margin"], line)
                check("payback_grid", -line, -vm)

        for t, states in activations.items():
            for mode in states:
                ix = (s, t, mode)
                ref = "up" if mode == "up_ffr" and "up" in states else "base"
                fast = mode in ("ffr", "up_ffr")
                for i in buses:
                    pv = v.get(("pv", *ix, i), 0)
                    check("PV", pv - d.pv_profile_mw[i][t] * sc.pv[t])
                    if fast:
                        check("fast_increment", abs(pv - v.get(("pv", s, t, ref, i), 0)))
                    if i in inv:
                        check("inverter", max(normals @ np.array([pv, v["qi", *ix, i]])) - v["ic", i])
                for i, a in stations.items():
                    ch, dis, y = (v[k, *ix, i] for k in ("ch", "dis", "cm"))
                    check(
                        "battery_power",
                        min(ch, dis),
                        ch + dis - v["sp", i],
                        ch - y * a.power_cap_max_mw,
                        dis - (1 - y) * a.power_cap_max_mw,
                    )
                    if mode == "base":
                        cost["battery_use"] += (
                            sc.weight
                            * c.weight[t]
                            * c.economics.dso_storage_throughput_cost_per_mwh
                            * (ch + dis)
                        )
                for i, a in loads.items():
                    red, reb = (v[k, *ix, i] for k in ("red", "reb"))
                    check("DR_power", max(red, reb) - v["dc", i])
                    if fast:
                        check(
                            "fast_increment",
                            abs(red - v["red", s, t, ref, i]),
                            abs(reb - v["reb", s, t, ref, i]),
                        )
                    check("DR_mode", min(red, reb), red - d.p_load_profile_mw[i][t] * sc.load[t])
                    if not fast:
                        y = v["rm", *ix, i]
                        check(
                            "DR_mode",
                            red - min(d.p_load_profile_mw[i][t] * sc.load[t], a.max_shift_mw) * y,
                            reb - a.max_shift_mw * (1 - y),
                        )
                    if mode == "up":
                        check("DR_power", reb - v["reb", s, t, "base", i])
                    if mode == "down":
                        check("DR_power", red - v["red", s, t, "base", i])
                    if mode == "base":
                        cost["DR_use"] += (
                            sc.weight * c.weight[t] * c.economics.dso_dr_cost_per_mwh * (red + reb)
                        )
                flow(t, mode)
            check(
                "aggregate_energy",
                0.5 * 0.95 * v["dd", t]
                - sum(a.soc_max_fraction * v["se", i] - v["soc", s, t, i] for i, a in stations.items()),
            )
        for day in sorted({h // 24 for h in r["t"]}):
            ts = [h for h in r["t"] if h // 24 == day]
            for i, a in stations.items():
                E = v["se", i]
                energy = a.initial_fraction * E

                def verify_soc(val, tag):
                    check(tag, a.soc_min_fraction * E - val, val - a.soc_max_fraction * E)

                for t in ts:
                    before = energy
                    energy += slope(t, "base", i)
                    check("SOC", abs(energy - v["soc", s, t, i]))
                    verify_soc(energy, "SOC")
                    for mode in activations[t][1:]:
                        if mode == "down":
                            stats["down_device_paths"] += 1
                        tag = "down_SOC" if mode == "down" else "activation_SOC"
                        # Four physical subintervals, then the remaining base hours, integrated from scratch.
                        e = before
                        for qtr in range(4):
                            call = mode if qtr == 0 else "base"
                            if qtr == 1 and mode in ("up", "down"):
                                call = mode
                            if qtr == 1 and mode == "up_ffr" and "up" in activations[t]:
                                call = "up"
                            e += 0.25 * slope(t, call, i)
                            verify_soc(e, tag)
                        for h in ts:
                            if h > t:
                                e += slope(h, "base", i)
                                verify_soc(e, tag)
                        check(tag, a.terminal_min_fraction * E - e)
                check("SOC", a.terminal_min_fraction * E - energy)
            running = {i: 0.0 for i in loads}
            for t in ts:
                for mode in ("up", "down"):
                    if mode not in activations[t]:
                        continue
                    e = running.copy()
                    for i in loads:
                        e[i] += 0.5 * net(t, mode, i)
                        check("DR_event", -e[i])
                        e[i] += 0.5 * net(t, "base", i)
                        check("DR_event", -e[i], e[i] - (ts[-1] - t) * v["dc", i])
                        stats["max_DR_debt"] = max(stats["max_DR_debt"], e[i])
                    for h in ts:
                        if h <= t:
                            continue
                        rec = {i: v["recover", s, t, mode, h, i] for i in loads}
                        for i, u in rec.items():
                            e[i] += u
                            check(
                                "DR_payback",
                                abs(u) - v["dc", i],
                                u - d.p_load_profile_mw[i][h] * sc.load[h],
                                -e[i],
                            )
                            stats["max_recovery_rebound_MW"] = max(stats["max_recovery_rebound_MW"], -u)
                        flow(h, "base", rec)
                    check("DR_payback", max(abs(a) for a in e.values()))
                for i in loads:
                    running[i] += net(t, "base", i)
                    check("DR_daily", -running[i], abs(running[i] - v["debt", s, t, i]))
            check("DR_daily", max(abs(a) for a in running.values()))
    return {k: (x if np.isfinite(x) else None) for k, x in stats.items()}
