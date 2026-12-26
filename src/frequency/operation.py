"""Economic, status-locked and free security redispatch on the same passive PCC network."""

from .year import C, U, T, I, par, evaluate, verify, np
import gurobipy as gp

qs = gp.quicksum
cache = {}


class Day:
    def __init__(self, h, secure, fixed):
        self.h = h
        self.secure = secure
        g = self.g = gp.Model()
        g.Params.OutputFlag = 0
        g.Params.Threads = 1
        g.Params.MIPGap = 0.0005
        g.Params.FeasibilityTol = 1e-8
        g.Params.IntFeasTol = 1e-9
        g.Params.DualReductions = 0
        g.Params.Seed = 42
        g.Params.NodefileStart = 0.15
        self.arr = {}

        def vars2(key, n=32, **kw):
            a = g.addVars(T, range(n), **kw)
            self.arr[key] = list(a.values())
            return a

        def cost(field):
            return {(t, i): getattr(a, field) for t in T for i, a in enumerate(U)}

        u = self.u = vars2("u", vtype="C" if fixed else "B", ub=1, obj=cost("no_load_cost_per_hour"))
        y = vars2("y", ub=1, obj=cost("startup_cost_per_start"))
        z = vars2("z", ub=1, obj=cost("shutdown_cost_per_stop"))
        p = self.p = vars2("p", obj=cost("marginal_cost_per_mwh"))
        r = self.r = vars2("r", obj=cost("upward_reserve_cost_per_mw_hour"))
        d = vars2("d", obj=cost("downward_reserve_cost_per_mw_hour"))
        vr = vars2("vr", 2, obj={(t, j): a.cost - a.curt for t in T for j, a in enumerate(C.vre)})
        a = vars2("ang", 24, lb=-3.14, ub=3.14)
        f = vars2("flow", len(C.tx_lines), lb=-gp.GRB.INFINITY)
        tx = C.tx
        add = g.addConstr
        self.ext = list((ext := g.addVars(T, 4, lb=-gp.GRB.INFINITY)).values())
        self.R = {}
        mass = par("p_max_mw") * par("inertia_constant_s") / 25
        tot = sum(v[0] for v in tx.load_profile_mw.values())
        for t in T:
            inj = {b: -tx.load_profile_mw[b][0] / tot * ext[t, 0] for b in tx.buses}
            inj[tx.pcc_bus_id] += ext[t, 3]
            for j, q in enumerate(C.vre):
                add(vr[t, j] <= ext[t, j + 1])
                inj[q.bus] += vr[t, j]
            add(a[t, 0] == 0)
            for j, l in enumerate(C.tx_lines):
                cap = l.capacity + l.increment * h["tx"][j]
                f[t, j].LB = -cap
                f[t, j].UB = cap
                add(f[t, j] == l.value_1 * (a[t, l.from_bus - 1] - a[t, l.to_bus - 1]))
                inj[l.from_bus] -= f[t, j]
                inj[l.to_bus] += f[t, j]
            R = self.R[t] = g.addVar()
            add(R == r.sum(t, "*"))
            add(R >= 0.02 * ext[t, 0])
            add(d.sum(t, "*") >= 0.005 * ext[t, 0])
            if secure:
                H = g.addVar()
                add(H == h["M"] + qs(mass[i] * u[t, i] for i in I))
            for i, q in enumerate(U):
                prev = u[t - 1, i] if t else int(q.initially_online)
                on, start, stop, L, A, B = [w[t, i] for w in (u, y, z, p, r, d)]
                inj[q.bus_id] += L
                add(on - prev == start - stop)
                add(start <= on)
                add(start <= 1 - prev)
                for var, n, lim in ((y, q.min_up_hours, on), (z, q.min_down_hours, 1 - on)):
                    add(qs(var[k, i] for k in range(max(0, t - n + 1), t + 1)) <= lim)
                add(L + A <= q.p_max_mw * on)
                add(L - B >= q.p_min_mw * on)
                add(A <= q.reserve_up_max_mw * on)
                add(B <= q.reserve_down_max_mw * on)
                if t:
                    change = L - p[t - 1, i]
                    add(
                        change
                        <= q.ramp_up_mw_per_hour * (on - start) + q.p_max_mw * start - q.p_min_mw * stop
                    )
                    add(
                        -change
                        <= q.ramp_down_mw_per_hour * (on - start) + q.p_max_mw * stop - q.p_min_mw * start
                    )
                if secure:
                    S = R - A
                    add(S >= 0.02 * ext[t, 0])
                    fast = h["cap"]
                    # Earliest feasible response, pointwise optimal at every step.
                    limit = 0.25 * (H - mass[i] * on + 18.75)
                    add(0.75 * L <= limit)
                    if q.p_max_mw > fast:
                        add(L <= fast + S + 30)
                        add(0.9875 * L - 0.2375 * fast <= limit)
                        add(L - 0.0125 * S - 0.25 * fast <= limit)
            for balance in inj.values():
                add(balance == 0)
        if not fixed:
            groups = {}
            for i, q in enumerate(U):
                groups.setdefault(tuple(x for k, x in vars(q).items() if k != "generator_id"), []).append(
                    i
                )
            for group in groups.values():
                for i, j in zip(group, group[1:]):
                    q = U[i]
                    if (
                        max(q.min_up_hours, q.min_down_hours) == 1
                        and min(q.ramp_up_mw_per_hour, q.ramp_down_mw_per_hour) >= q.p_max_mw
                    ):
                        for t in T:
                            add(u[t, i] >= u[t, j])
                    else:
                        add(u.sum("*", i) >= u.sum("*", j))
        self.cuts = []
        g.update()

    def cut(self, t, i, u, M, hour, disc):
        # Given a surviving UC pattern, the impulse multipliers are constants.
        w = np.zeros(3)
        if disc:
            for k in range(round(hour * 4)):
                w += (0.25 / (M + 18.75)) * (
                    np.array([1.0, min((k + 0.5) / 40, 1), min((k + 0.5) / 2, 1)]) - 150 * w
                )
        else:
            tau = M / 150

            def ramp(T):
                a = min(T, hour)
                return (a - tau * np.exp(-(hour - a) / tau) * (-np.expm1(-a / tau))) / (150 * T)

            w = np.array([-np.expm1(-hour / tau) / 150, ramp(10), ramp(0.5)])
        a, b, c = w
        mismatch = qs((1 - self.u[t, j] if u[t, j] > 0.5 else self.u[t, j]) for j in I if j != i)
        limit = (0.0625 if hour == 0.25 else 0.5) + 400 * a * mismatch
        L = self.p[t, i]
        S = self.R[t] - self.r[t, i]
        F = self.h["cap"]
        for lhs in [(a - c) * L, (a - b) * L - (c - b) * F, a * L - b * S - c * F]:
            self.cuts.append(self.g.addConstr(lhs <= limit))

    def run(self, x, fixed=None):
        g = self.g
        h = self.h
        if self.cuts:
            g.remove(self.cuts)
            self.cuts = []
        g.reset(1)
        for k in ("LB", "UB"):
            g.setAttr(k, self.ext, x.ravel().tolist())
            if fixed is not None:
                g.setAttr(k, self.arr["u"], fixed.round().ravel().tolist())
        g.ObjCon = sum(v.curt * x[:, j + 1].sum() for j, v in enumerate(C.vre))
        runtime = 0.0
        lb = -np.inf
        target = 0.0005
        g.Params.MIPGap = target
        for it in range(1, 101):
            g.Params.TimeLimit = max(0.1, 180 - runtime) if target == 0.0005 else gp.GRB.INFINITY
            g.optimize()
            runtime += g.Runtime
            if g.Status == 9:
                target = 0.001
                g.Params.TimeLimit = gp.GRB.INFINITY
                g.Params.MIPGap = target
                g.optimize()
                runtime += g.Runtime
            info = dict(
                target=target,
                relaxed=target > 0.0005,
                status=g.Status,
                seconds=runtime,
                rounds=it,
                added=len(self.cuts),
            )
            if g.Status == 3:
                return info, None
            assert g.Status == 2, g.Status
            v = {k: np.array(g.getAttr("X", a)).reshape(24, -1) for k, a in self.arr.items()}
            lb = max(lb, g.ObjBound)
            if self.secure:
                q, bad, times = evaluate(h, x, v)
                if len(bad):
                    for j in bad:
                        t, i = divmod(int(j), 32)
                        m = par("p_max_mw") * par("inertia_constant_s") / 25
                        M = h["M"] + m @ v["u"][t].round() - m[i] * round(v["u"][t, i])
                        for timepoint in (0.25, times[j]):
                            self.cut(t, i, v["u"], M, timepoint, False)
                        for step in range(2, 81):
                            self.cut(t, i, v["u"], M, step * 0.25, True)
                    continue
            a = verify(h, x, v, g.ObjVal, self.secure, fixed)
            assert lb <= g.ObjVal + 0.001 and (g.ObjVal - lb) / g.ObjVal <= target + 1e-8
            return dict(**info, LB=lb, UB=g.ObjVal, gap=(g.ObjVal - lb) / g.ObjVal, **a), v
        raise RuntimeError("cut loop")


def day(h, x, mode, fixed=None):
    key = h["name"], mode
    if key not in cache:
        cache[key] = Day(h, mode != "ECO_net", mode == "heldUC")
    return cache[key].run(x, fixed)
