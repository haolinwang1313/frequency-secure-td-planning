"""Planning model with feeder service states and selectable outage criteria."""

from types import SimpleNamespace
import gurobipy as gp
from .data import config, vector, load, INPUT
from .feeder import feeder
from .tighten import economic_hull, strengthen_relaxation

qs = gp.quicksum


def passive(z):
    for t in z.T:
        net = sum(a[t] for a in z.c.dx.pv_profile_mw.values()) - sum(
            a[t] for a in z.c.dx.p_load_profile_mw.values()
        )
        z.var("pcc", t, lb=net, ub=net)
        for k in ["du", "dd", "df"]:
            z.var(k, t, ub=0)


def build(
    scenario="VRE-020",
    plan="FS-D",
    *,
    rule="reference",
    delay=False,
    hours=1,
    credit=False,
    separate=False,
    delivery=None,
    investment=None,
    storage=None,
    small=False,
    grid=None,
):
    """Build without solving. Scenario names match files in data/inputs."""
    rate = 0.25
    if scenario in ("C0", "C1", "C2", "C3", "C4", "P1", "P2", "P3", "P4", "P5", "P6"):
        spec = load(INPUT / (scenario + ".json"))
        c = config(spec["scenario"])
        plan = spec["role"]
        rate = spec["rocof"]
        c.ffr.energy_capacity_max_mwh = spec["energy_max"]
        c.ffr.sustained_duration_hours = c.dx.reserve_duration_ffr_hours = spec["hold_min"] / 60
        c.inertia_price = spec.get("inertia_price", c.inertia_price)
        separate = spec["separate"] and not delivery
    else:
        c = config(scenario)
    if scenario == "uc":
        plan = "J-ECO"
        rule = "uc"
        c.stor = []
    for unit in c.units:
        if hasattr(unit, "limit"):
            unit.limit = tuple(unit.limit)
    damping = getattr(c, "damping", 150.0)
    joint = plan.startswith("J-")
    role = plan.removeprefix("J-")
    assert role in ("ECO", "Static reserve", "FS-D", "FS-T", "No feeder FFR", "BothOff")
    assert rule in ("reference", "uc", "instant", "zero", "native")
    assert hours in (1, 24)
    assert not delivery or (
        delivery in ("proof", "dispatch")
        and (
            scenario == "C4"
            or (scenario == "VRE-020" and ((hours == 24 and not credit) or (hours == 1 and credit)))
        )
    )
    assert not joint or rule != "instant"
    g = gp.Model()
    g.Params.OutputFlag = 0
    g.Params.Threads = 4
    g.Params.Seed = 42
    g.Params.FeasibilityTol = 1e-8
    g.Params.IntFeasTol = 1e-9
    g.Params.NodefileStart = 0.35
    old = credit
    days = (
        [list(range(13, 19))] if small else [list(range(h, h + 24)) for h in range(0, len(c.weight), 24)]
    )
    T = sum(days, [])
    U = {a.generator_id: a for a in c.units}
    V = {}

    def var(*key, lb=0, ub=gp.GRB.INFINITY, cost=0, kind="C"):
        assert key not in V
        v = V[key] = g.addVar(lb=lb, ub=ub, vtype=kind, obj=cost)
        return v

    eco = role in ("ECO", "Static reserve")
    z = SimpleNamespace(
        g=g,
        c=c,
        days=days,
        T=T,
        U=U,
        stage=8,
        role=role,
        joint=joint,
        eco=eco,
        hours=hours,
        rate=rate,
        damping=damping,
        delay=delay,
        separate=separate,
        short=bool(delivery),
        rule=rule,
        old=old,
        small=small,
        grid=grid,
        V=V,
        var=var,
        events=[],
        bits={},
        storage=vector(storage)[1] if storage else None,
        blocks={},
        exceptions={},
    )
    add = g.addConstr
    tx = c.tx

    z.parts = []
    for j, cc in enumerate([c] + getattr(c, "extra", [])):
        vv = {}

        def local(*key, **kwargs):
            vv[key] = var(*((("fd", j) if j else ()) + key), **kwargs)
            return vv[key]

        child = SimpleNamespace(**dict(vars(z), c=cc, V=vv, var=local))
        if rule == "uc":
            passive(child)
        else:
            feeder(child)
        z.parts.append(child)

    def service(k, t):
        return qs(child.V[k, t] for child in z.parts)

    for l in c.tx_lines:
        var(
            "tx",
            l.line_id,
            kind="B",
            ub=int(rule != "uc" and l.increment > 0) if scenario in ("uc", "frozen") else 1,
            cost=l.investment_cost if l.increment else 0,
        )
    groups = {}
    for j, (i, a) in enumerate(U.items()):
        groups.setdefault(tuple(v for k, v in vars(a).items() if k != "generator_id"), []).append(i)
        for day in days:
            for t in day:
                free = joint and (not small or i in (12, 13, 14))
                for key, src, cost in [
                    ("u", "unit_on", a.no_load_cost_per_hour * c.weight[t]),
                    ("vstart", "startup", a.startup_cost_per_start * c.start_weight[t]),
                    ("wstop", "shutdown", a.shutdown_cost_per_stop * c.start_weight[t]),
                ]:
                    val = getattr(c.regime, src)[t][j]
                    var(
                        key,
                        t,
                        i,
                        lb=0 if free else val,
                        ub=1 if free else val,
                        kind="B" if free and key == "u" else "C",
                        cost=cost,
                    )
                u, v, w = (V[k, t, i] for k in ("u", "vstart", "wstop"))
                if t != day[0]:
                    prev = V["u", t - 1, i]
                elif small:
                    prev = c.regime.unit_on[t - 1][j]
                else:
                    prev = int(a.initially_online)
                # The two transition indicators are exact for binary status.
                add(u - prev == v - w)
                add(v <= u)
                add(v <= 1 - prev)
                for flag, dur, limit in [
                    ("vstart", a.min_up_hours, u),
                    ("wstop", a.min_down_hours, 1 - u),
                ]:
                    add(qs(V[flag, h, i] for h in range(max(day[0], t - dur + 1), t + 1)) <= limit)
                p = var("p", t, i, cost=a.marginal_cost_per_mwh * c.weight[t])
                up = var("ru", t, i, cost=a.upward_reserve_cost_per_mw_hour * c.weight[t])
                down = var("rd", t, i, cost=a.downward_reserve_cost_per_mw_hour * c.weight[t])
                add(p + up <= a.p_max_mw * u)
                if hasattr(a, "limit"):
                    add(p + up <= a.limit[t] * u)
                add(p - down >= a.p_min_mw * u)
                add(up <= a.reserve_up_max_mw * int(a.primary_reserve_eligible) * u)
                add(down <= a.reserve_down_max_mw * int(a.primary_reserve_eligible) * u)
                if t > day[0]:
                    add(p - V["p", t - 1, i] <= a.ramp_up_mw_per_hour + v * a.p_max_mw)
                    add(V["p", t - 1, i] - p <= a.ramp_down_mw_per_hour + w * a.p_max_mw)
    if joint and not small:
        for ids in groups.values():
            a = U[ids[0]]
            fast = (
                max(a.min_up_hours, a.min_down_hours) <= 1
                and min(a.ramp_up_mw_per_hour, a.ramp_down_mw_per_hour) >= a.p_max_mw
            )
            for i, j in zip(ids, ids[1:]):
                for batch in [[h] for h in T] if fast else days:
                    add(qs(V["u", t, i] - V["u", t, j] for t in batch) >= 0)
    for t in T:
        inj = {
            b: gp.LinExpr(-tx.load_profile_mw[b][t] + getattr(tx, "tie", {}).get(b, 0)) for b in tx.buses
        }
        for i, a in U.items():
            inj[a.bus_id] += V["p", t, i]
        for j, r in enumerate(c.vre):
            p = var("vre", t, j, cost=r.cost * c.weight[t])
            loss = var("curt", t, j, cost=r.curt * c.weight[t])
            add(p + loss == r.power[t])
            inj[r.bus] += p
        for child in z.parts:
            inj[child.c.tx.pcc_bus_id] += child.V["pcc", t]
        theta = {b: var("angle", t, b, lb=-3.14, ub=3.14) for b in tx.buses}
        add(theta[tx.buses[0]] == 0)
        for l in c.tx_lines:
            flow = var("flow", t, l.line_id, lb=-gp.GRB.INFINITY)
            add(flow == l.value_1 * (theta[l.from_bus] - theta[l.to_bus]))
            cap = l.capacity + l.increment * V["tx", l.line_id]
            add(flow <= cap)
            add(flow >= -cap)
            inj[l.from_bus] -= flow
            inj[l.to_bus] += flow
        for b in tx.buses:
            add(inj[b] == 0)

        supply = qs(V["ru", t, i] for i in U) + (
            service("du", t) + service("df", t) if old else service("du", t)
        )
        add(supply >= tx.reserve_up_requirement_mw[t])
        add(qs(V["rd", t, i] for i in U) + service("dd", t) >= tx.reserve_down_requirement_mw[t])
        if role != "ECO":
            for i in U:
                add(supply - V["ru", t, i] >= tx.reserve_up_requirement_mw[t])

    z.mass = {i: 2 * a.inertia_constant_s * a.p_max_mw / c.nominal_Hz for i, a in U.items()}
    if not eco:
        if small:
            z.grid = [280, 340, 400] if grid is None else [grid]
        else:
            z.grid = [0, c.grid_max]
        k = z.k = var("k", lb=min(z.grid), ub=max(z.grid), cost=c.grid_step * c.inertia_price, kind="I")
        if small:
            sel = {v: var("sel", v, kind="B") for v in z.grid}
            add(qs(sel.values()) == 1)
            add(k == qs(v * y for v, y in sel.items()))
            z.bits = [(y, v * c.grid_step) for v, y in sel.items()]
        elif joint:
            z.bits = [
                (var("bit", j, kind="B"), c.grid_step * 2**j) for j in range(c.grid_max.bit_length())
            ]
            add(k * c.grid_step == qs(w * x for x, w in z.bits))
        ffr = c.ffr
        assert not ffr.counts_toward_static_reserve and min(ffr.availability_profile) == 1
        power = var(
            "tp",
            ub=ffr.power_capacity_max_mw if role != "BothOff" else 0,
            cost=ffr.annual_power_cost_per_mw_year,
        )
        energy = var("te", ub=ffr.energy_capacity_max_mwh, cost=ffr.annual_energy_cost_per_mwh_year)
        add(energy >= ffr.sustained_duration_hours * power)
        for t in T:
            inertia = qs(z.mass[i] * V["u", t, i] for i in U) + c.grid_step * k
            primary = qs(V["ru", t, i] for i in U) + service("du", t)
            for i in U:
                M = inertia - z.mass[i] * V["u", t, i]
                L = V["p", t, i]
                if rule in ("native", "zero"):
                    P = primary - V["ru", t, i]
                    F = power + service("df", t)
                    add(P + F >= L)
                    if rule == "native":
                        add(L <= 0.25 * M)
                    else:
                        add(L - 0.0125 * P - 0.25 * F <= 0.25 * M)
                    for x in (0.5, 2.0, 4.0, 6.0, 8.0, 10.0):
                        add(x * L - 0.05 * x * x * P - (x - 0.25) * F <= 0.5 * M)
                    z.events.append((t, i, L, P, F, M))
                else:
                    P, D, F = (var(key, t, i) for key in ("pri", "dcall", "tcall"))
                    add(P <= primary - V["ru", t, i])
                    add(D <= service("df", t))
                    add(F <= power)
                    add(ffr.sustained_duration_hours * F <= energy)
                    add(P + D + F <= L)
                    if rule == "instant":
                        add(L <= 0.25 * M)
                    else:
                        add(
                            L - 0.0125 * P - (0.09 if delay else 0.25) * (D + F)
                            <= rate * (M + 0.125 * damping)
                        )
                    add(L - P - D - F <= 0.2 * damping)
                    z.events.append((t, i, L, P, D, F))
    g.update()
    if not eco:
        k.BranchPriority = 100
        if joint:
            for key, v in V.items():
                if key[0] == "tx":
                    v.BranchPriority = 95
                if key[0] == "u":
                    v.BranchPriority = 20
    z.offer_vars = [v for child in z.parts for key, v in child.V.items() if key[0] in ("du", "dd", "df")]
    if role == "FS-T":
        for v in z.offer_vars:
            v.UB = 0
    if role in ("No feeder FFR", "BothOff"):
        for t in T:
            V["df", t].UB = 0
    g.update()

    if scenario in ("frozen", "uc"):
        for i, a in z.U.items():
            if a.technology in ("HYDRO", "ROR", "NUCLEAR"):
                for t in z.T:
                    g.addConstr(z.V["u", t, i] == 1)
                    if hasattr(a, "limit"):
                        g.addConstr(z.V["p", t, i] == a.limit[t])
    if scenario == "VRE-060" and plan == "J-Static reserve":
        strengthen_relaxation(z)
    elif eco and not joint and scenario != "frozen":
        economic_hull(z)
    if investment:
        assert scenario == "extra"
        _, design = vector("VRE-020_" + investment)
        for key, x in V.items():
            if key[0] in ("tx", "dx", "k", "tp", "te", "sp", "se", "dc", "ic"):
                x.LB = x.UB = round(design[key]) if x.VType != "C" else design[key]
    if delivery:
        parent = "C4" if scenario == "C4" else ("sep_24h_new" if hours == 24 else "sep_1h_old")
        ref, values = vector(parent)
        if delivery == "proof" and hours == 1:
            strengthen_relaxation(z)
        g.addConstr(g.getObjective() <= ref["UB"] + ref["UB"] * ref["target"])
        g.setObjective(qs(x for key, x in V.items() if key[0] == "short"))
        if delivery == "dispatch":
            for key, x in V.items():
                if key in values:
                    value = values[key]
                    x.LB = x.UB = round(value) if x.VType != "C" else max(x.LB, min(x.UB, value))
    g.update()
    return z
