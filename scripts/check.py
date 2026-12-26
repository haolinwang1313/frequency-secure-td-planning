"""Independent cost and physical checks of the stored main plans."""

import csv, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frequency.data import DATA, RAW, sha
from frequency.check import verify


def records(name):
    with (DATA / "records" / f"{name}.csv").open() as f:
        return {r["scenario"] + "_" + r["plan"]: r for r in csv.DictReader(f)}


def check_year():
    import numpy as np
    from frequency.year import profile, hardware, verify as verify_day

    dates, inputs, _ = profile()
    designs = {plan: hardware(plan) for plan in ("FS-D", "J-FS-D")}
    with (DATA / "records/operation_daily.csv").open() as stream:
        rows = {(r["date"], r["design"], r["mode"]): r for r in csv.DictReader(stream)}
    assert len(rows) == 366 * 2 * 3
    count = 0
    for date, x in zip(dates, inputs, strict=True):
        for plan, h in designs.items():
            path = RAW / "year" / f"annual_{date}_{plan}.npz"
            with np.load(path) as stored:
                for mode in ("ECO_net", "heldUC", "FS_reUC"):
                    row = rows[date, plan, mode]
                    assert row["investment"] == h["sha"]
                    if row["status"] == "3":
                        assert mode == "heldUC" and mode + "_u" not in stored
                        continue
                    assert row["status"] == "2"
                    locked = stored["ECO_net_u"].round() if mode == "heldUC" else None
                    values = {
                        k.removeprefix(mode + "_"): stored[k]
                        for k in stored.files
                        if k.startswith(mode + "_")
                    }
                    result = verify_day(
                        h,
                        x,
                        values,
                        float(row["UB_solver"]),
                        mode != "ECO_net",
                        locked,
                        (int(row["worst_t"]), int(row["worst_g"])),
                    )
                    for k, value in result.items():
                        if k == "safe":
                            assert bool(value) == (row[k] == "True")
                        else:
                            assert abs(value - float(row[k])) < 1e-7, (path, mode, k)
                    count += 1
    print("Daily vectors checked", count, "infeasible records", len(rows) - count)


def main():
    assert "gurobipy" not in sys.modules
    matrix, costs, checks = map(records, ["matrix", "costs", "verification"])
    assert len(matrix) == 27
    stats = []
    for name, row in matrix.items():
        result = verify(name)
        e = result["events"]
        a = checks[name]
        assert (
            result["sha256"]
            == row["solution_sha256"]
            == costs[name]["solution_sha256"]
            == a["solution_sha256"]
        )
        assert sum(result["tests"].values()) == int(a["tested"])
        for k in [
            "n",
            "positive",
            "disc_violations",
            "rk_fail",
            "rk_pos_fail",
            "rk_rate_fail",
            "rk_nadir_fail",
            "rk_eq_fail",
            "max_rate",
            "max_drop",
            "max_held",
            "max_20s",
            "max_discrete_vs_RK4",
            "RK4_sampling_peak_error",
        ]:
            assert math.isclose(e[k], float(row[k]), rel_tol=0, abs_tol=1e-10), (name, k, e[k], row[k])
        for k, value in result["cost"].items():
            assert abs(value - float(costs[name][k])) < 0.01, (name, k)
        assert abs(result["max_error"] - float(a["max_residual"])) < 1e-9
        stats.append(
            [
                result["max_error"],
                result["cost"]["USD_error"],
                e["n"],
                e["positive"],
                e["rk_fail"],
                int(a["tested"]),
            ]
        )
        print(name, *stats[-1], flush=True)
    print(
        "Max residual and USD error, totals for pairs, losses, failures and tests",
        *[op(col) for op, col in zip((max, max, sum, sum, sum, sum), zip(*stats))],
    )
    with (RAW / "manifest.csv").open() as stream:
        for r in csv.DictReader(stream):
            assert sha(RAW / (r["case"] + ".json.gz")) == r["sha256"]
    with (DATA / "records/operation_daily_cost.csv").open() as stream:
        for r in csv.DictReader(stream):
            assert sha(RAW / "year" / f"annual_{r['date']}_{r['design']}.npz") == r["sha256"]

    check_year()


if __name__ == "__main__":
    main()
