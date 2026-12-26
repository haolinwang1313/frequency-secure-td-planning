"""Implied inequalities for economic redispatch. No extra physical restrictions."""


def economic_hull(z):
    add = z.g.addConstr
    c, v = z.c, z.V
    for sc in c.scenarios:
        s = sc.id
        for day in z.days:
            for t in day:
                for a in c.stor:
                    i = a.bus_id
                    E = v["se", i]
                    start = a.initial_fraction * E if t == day[0] else v["soc", s, t - 1, i]
                    lo = a.soc_min_fraction * E
                    hi = a.soc_max_fraction * E
                    # Nonnegative SOC headroom and mutual exclusion imply both bounds.
                    add(a.eta_charge * v["ch", s, t, "base", i] <= hi - start)
                    add(v["dis", s, t, "base", i] <= a.eta_discharge * (start - lo))
                    for state in ("up", "down"):
                        if ("ch", s, t, state, i) not in v:
                            continue
                        add(0.5 * a.eta_charge * v["ch", s, t, state, i] <= hi - start)
                        add(0.5 * v["dis", s, t, state, i] <= a.eta_discharge * (start - lo))
                for a in c.dr:
                    i = a.bus_id
                    prior = 0 if t == day[0] else v["debt", s, t - 1, i]
                    add(v["reb", s, t, "base", i] <= prior)
                    add(v["debt", s, t, i] <= (day[-1] - t) * v["dc", i])
    z.g.update()


def strengthen_relaxation(z):
    """Additional implied bounds. Applies to a restart on the identical physical problem."""
    economic_hull(z)
    add = z.g.addConstr
    c, v = z.c, z.V
    for sc in c.scenarios:
        s = sc.id
        for day in z.days:
            for t in day:
                for a in c.stor:
                    i = a.bus_id
                    E = v["se", i]
                    e = a.initial_fraction * E if t == day[0] else v["soc", s, t - 1, i]
                    for st in ("ffr", "up_ffr"):
                        if ("ch", s, t, st, i) not in v:
                            continue
                        add(0.25 * a.eta_charge * v["ch", s, t, st, i] <= a.soc_max_fraction * E - e)
                        add(
                            0.25 * v["dis", s, t, st, i] <= a.eta_discharge * (e - a.soc_min_fraction * E)
                        )
    if z.joint:
        # Ramps interpolate between the on/on, off/on and on/off cases.
        for i, a in z.U.items():
            for day in z.days:
                for t in day[1:]:
                    u, y, w = v["u", t, i], v["vstart", t, i], v["wstop", t, i]
                    delta = v["p", t, i] - v["p", t - 1, i]
                    add(delta <= a.ramp_up_mw_per_hour * (u - y) + a.p_max_mw * y - a.p_min_mw * w)
                    add(-delta <= a.ramp_down_mw_per_hour * (u - y) + a.p_max_mw * w - a.p_min_mw * y)
    z.g.update()
