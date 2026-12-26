"""Standalone physical verifier. No optimizer, model builder or solver residuals."""

from collections import defaultdict
import numpy as np
from .data import vector, config, sha, INPUT
from .frequency import verify_events
from .distribution import distribution


def auxiliary_rows(r, v, c, check):
    """Rebuild nonphysical symmetry rows and implied economic/fast-state bounds."""
    if r["joint"] and not r["small"]:
        groups = defaultdict(list)
        for u in c.units:
            groups[tuple(sorted((k, x) for k, x in vars(u).items() if k != "generator_id"))].append(u)
        for members in groups.values():
            for a, b in zip(members, members[1:]):
                independent = (
                    a.min_up_hours <= 1
                    and a.min_down_hours <= 1
                    and a.ramp_up_mw_per_hour >= a.p_max_mw
                    and a.ramp_down_mw_per_hour >= a.p_max_mw
                )
                width = 1 if independent else 24
                for first in range(0, 48, width):
                    left = sum(v["u", t, a.generator_id] for t in range(first, first + width))
                    right = sum(v["u", t, b.generator_id] for t in range(first, first + width))
                    check("UC_order", right - left)
    if r.get("project_fast", False):
        for key, value in v.items():
            if len(key) > 3 and key[3] == "up_ffr" and key[2] % 24 not in c.dx.activation_time_windows.up:
                check("common_fast", abs(v["du", key[2]]), abs(value - v[key[:3] + ("ffr",) + key[4:]]))
    if r.get("strong") and r["joint"]:
        for a in c.units:
            i = a.generator_id
            for t in r["t"]:
                if t % 24 == 0:
                    continue
                change = v["p", t, i] - v["p", t - 1, i]
                birth, stop = v["vstart", t, i], v["wstop", t, i]
                both = v["u", t - 1, i] - stop
                check(
                    "hull_ramp",
                    change - both * a.ramp_up_mw_per_hour - birth * a.p_max_mw + stop * a.p_min_mw,
                    -change - both * a.ramp_down_mw_per_hour - stop * a.p_max_mw + birth * a.p_min_mw,
                )
    if not (r.get("strong") or (r["eco"] and not r["joint"])):
        return
    for sc in c.scenarios:
        s = sc.id
        for t in r["t"]:
            for dev in c.stor:
                i = dev.bus_id
                e = v["se", i]
                before = dev.initial_fraction * e if t % 24 == 0 else v["soc", s, t - 1, i]
                for mode, h in [
                    ("base", 1.0),
                    ("down", 0.5),
                    ("up", 0.5),
                    ("ffr", 0.25),
                    ("up_ffr", 0.25),
                ]:
                    if ("ch", s, t, mode, i) not in v:
                        continue
                    after_charge = before + h * v["ch", s, t, mode, i] * dev.eta_charge
                    after_discharge = before - h * v["dis", s, t, mode, i] / dev.eta_discharge
                    check(
                        "hull_SOC",
                        after_charge - e * dev.soc_max_fraction,
                        e * dev.soc_min_fraction - after_discharge,
                    )
            for dr in c.dr:
                i = dr.bus_id
                before = 0 if t % 24 == 0 else v["debt", s, t - 1, i]
                check(
                    "hull_DR",
                    v["reb", s, t, "base", i] - before,
                    v["debt", s, t, i] - (23 - t % 24) * v["dc", i],
                )


def verify(name):
    r, v = vector(name)
    SC = name.split("_")[0]
    c = config(SC)
    CASE = INPUT / (SC + ".json")
    cost = defaultdict(float)
    err = defaultdict(float)
    counts = defaultdict(int)

    def check(label, *vals):
        high = max(vals)
        if not all(map(np.isfinite, vals)):
            raise ValueError((label, vals))
        err[label] = max(err[label], float(high))
        counts[label] += len(vals)

    check(
        "consistency",
        r["LB"] - r["UB"],
        abs(r["gap"] - (r["UB"] - r["LB"]) / abs(r["UB"])),
        r["gap"] - r["target"],
    )
    assert r["scenario"] == SC and r["reference_hash"] == c.hash
    assert (
        r["stage"] == 8
        and r["hours"] == 1
        and not any(r[k] for k in ("credit", "small", "prewindow", "storage", "project_fast"))
    )
    assert r["strong"] == (SC == "VRE-060" and r["name"] == "VRE-060_J-Static reserve")
    assert r["method"] == "outer" and r["config_hash"] == sha(CASE)
    assert r["t"] == (list(range(13, 19)) if r["small"] else list(range(48)))
    assert (
        r["iterations"] == len(r["rounds"])
        and r["initial_blocks"] + r["added_blocks"] == r["rounds"][-1]["blocks"]
    )
    for key, x in v.items():
        if key[0] not in ("pcc", "qc", "q", "pL", "qL", "qi", "recover", "angle", "flow"):
            check("nonnegative", -x)
        if key[0] in ("u", "vstart", "wstop", "tx", "dx", "cm", "rm", "bit", "sel", "lt", "gt"):
            check("integral", min(abs(x), abs(1 - x)))
    if r["storage"]:
        _, f = vector(r["storage"])
        for dev in c.stor:
            for k in ["sp", "se"]:
                check("capacity_lock", abs(v[k, dev.bus_id] - f[k, dev.bus_id]))
    tx = c.tx
    for l in c.tx_lines:
        if l.increment > 0:
            cost["transmission"] += v["tx", l.line_id] * l.investment_cost
    for t in r["t"]:
        start = max(r["t"][0], t // 24 * 24)
        inj = {b: -tx.load_profile_mw[b][t] for b in tx.buses}
        inj[tx.pcc_bus_id] += v["pcc", t]
        for j, a in enumerate(c.units):
            i = a.generator_id
            u, y, w, p, up, dn = (v[k, t, i] for k in ("u", "vstart", "wstop", "p", "ru", "rd"))
            if not r["joint"] or (r["small"] and i not in (12, 13, 14)):
                check(
                    "frozen",
                    abs(u - c.regime.unit_on[t][j]),
                    abs(y - c.regime.startup[t][j]),
                    abs(w - c.regime.shutdown[t][j]),
                )
            if t != start:
                prev = v["u", t - 1, i]
            elif r["small"]:
                prev = c.regime.unit_on[t - 1][j]
            else:
                prev = int(a.initially_online)
            check(
                "UC",
                abs(u - prev - y + w),
                y + w - 1,
                sum(v["vstart", h, i] for h in range(max(start, t - a.min_up_hours + 1), t + 1)) - u,
                sum(v["wstop", h, i] for h in range(max(start, t - a.min_down_hours + 1), t + 1)) + u - 1,
            )
            check(
                "generator",
                p + up - a.p_max_mw * u,
                a.p_min_mw * u + dn - p,
                up - a.reserve_up_max_mw * u * int(a.primary_reserve_eligible),
                dn - a.reserve_down_max_mw * u * int(a.primary_reserve_eligible),
            )
            if t != start:
                check(
                    "ramp",
                    p - v["p", t - 1, i] - a.ramp_up_mw_per_hour - y * a.p_max_mw,
                    v["p", t - 1, i] - p - a.ramp_down_mw_per_hour - w * a.p_max_mw,
                )
            inj[a.bus_id] += p
            cost["fuel"] += p * a.marginal_cost_per_mwh * c.weight[t]
            cost["no_load"] += u * a.no_load_cost_per_hour * c.weight[t]
            cost["startup_shutdown"] += (
                y * a.startup_cost_per_start + w * a.shutdown_cost_per_stop
            ) * c.start_weight[t]
            cost["up_cost"] += up * a.upward_reserve_cost_per_mw_hour * c.weight[t]
            cost["down_cost"] += dn * a.downward_reserve_cost_per_mw_hour * c.weight[t]
        for j, a in enumerate(c.vre):
            p = v["vre", t, j]
            check("VRE", abs(p + v["curt", t, j] - a.power[t]))
            inj[a.bus] += p
            cost["renewables"] += (p * a.cost + v["curt", t, j] * a.curt) * c.weight[t]
        check(
            "phase_angle",
            abs(v["angle", t, tx.buses[0]]),
            max(abs(v["angle", t, b]) for b in tx.buses) - 3.14,
        )
        for l in c.tx_lines:
            line = l.line_id
            p = l.value_1 * (v["angle", t, l.from_bus] - v["angle", t, l.to_bus])
            check(
                "DC_flow", abs(p - v["flow", t, line]), abs(p) - l.capacity - v["tx", line] * l.increment
            )
            inj[l.from_bus] -= p
            inj[l.to_bus] += p
        check("DC_balance", max(map(abs, inj.values())))
    cost["inertia"] = v.get(("k",), 0) * c.grid_step * c.inertia_price
    cost["ffr_power"] = v.get(("tp",), 0) * c.ffr.annual_power_cost_per_mw_year
    cost["ffr_energy"] = v.get(("te",), 0) * c.ffr.annual_energy_cost_per_mwh_year
    auxiliary_rows(r, v, c, check)
    dx = distribution(r, v, c, check, cost)
    freq = verify_events(r, v, c, check)
    terms = dict(cost)
    total = sum(cost.values())

    def sumcost(keys):
        return sum(cost[k] for k in keys.split())

    op = sumcost("fuel no_load startup_shutdown up_cost down_cost renewables battery_use DR_use")
    dx_inv = sumcost("dx_line storage_P storage_E DR_cap inverter")
    ffr_inv = sumcost("ffr_power ffr_energy")
    diff = abs(total - r["UB"])
    check(
        "metadata",
        abs(v.get(("tp",), 0) - r["TSO_MW"]),
        abs(v.get(("te",), 0) - r["TSO_MWh"]),
        abs(max(v["df", h] for h in r["t"]) - r["DSO_MW"]),
        abs(sum(v["sp", a.bus_id] for a in c.stor) - r["storage_MW"]),
        abs(sum(v["se", a.bus_id] for a in c.stor) - r["storage_MWh"]),
    )
    if max(err.values()) > 1e-6 or diff > 0.01:
        raise ValueError((name, err, diff))
    record = dict(
        name=name,
        sha256=r["sha256"],
        errors=dict(err),
        tests=dict(counts),
        max_error=max(err.values()),
        cost={**terms, "op": op, "dx_inv": dx_inv, "ffr_inv": ffr_inv, "sum": total, "USD_error": diff},
        dx=dx,
        events=freq,
    )

    return record
