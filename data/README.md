# Data description

## Files and units

* `inputs/` holds the JSON cases, the 2020 daily test inputs (`profiles.csv`, `passive.csv`) and cost assumptions. In the reference cases, `tx` and `dx` describe the transmission and distribution networks. The first 24 hours are 21 April with weight 180 and the next 24 are 7 January with weight 185. Each day starts independently.
* `solutions/` holds the planning solutions. Each row of a compressed `<case>.json.gz` contains a variable name, its indices and the value last. The separate `<case>.json` gives run parameters. `manifest.csv` gives the SHA-256 of each compressed file. `solutions/year/` holds 732 daily NumPy archives.
* `records/` holds the reference values that `scripts/check.py` compares with its own calculation: costs, frequency checks and constraint residuals of the 27 main plans, and the daily operation with its file hashes.
* Monetary amounts use 2025 USD. Annual planning costs include investment and weighted operation. Daily costs cover operation only. Power is in MW, energy in MWh, apparent power in MVA, inertia in MW s/Hz, damping in MW/Hz and rate of change of frequency (RoCoF) in Hz/s. Unscaled gaps and solver targets are fractions.
* `UB` is a feasible cost and `LB` a solver lower bound.

## Plans and variables

`VRE-000`, `VRE-020` and `VRE-060` denote 0%, 20% and 60% available variable renewable energy. ECO schedules economic operation. Static reserve adds a post-contingency reserve constraint. FS-T imposes frequency limits with transmission services and FS-D admits feeder services. No feeder FFR permits feeder reserve alone. The J- prefix denotes joint optimization of unit commitment (UC) and investment, while the other plans keep a fixed UC schedule.

| Variable | Meaning |
| --- | --- |
| t, g | Zero-based hour and generator ID. An event trips g in hour t. |
| u, vstart, wstop, p | Online, start and stop indicators, and generation |
| ru, rd, pri | Scheduled upward and downward reserve, and primary frequency response activated in each event |
| k, tp, te | Additional inertia in grid increments, transmission fast frequency response (FFR) power and energy |
| pcc, du, dd, df | Exchange at the point of common coupling (positive export), upward reserve, downward reserve and feeder FFR |
| sp, se, soc, ch, dis | Battery power and energy capacity, state of charge, charging and discharge |
| dcall, tcall | Feeder and transmission FFR activated in each event |

## Other cases

* `C0` repeats the 20% reference. `C1` uses 0.50 Hz/s. `C2` and `C3` sustain FFR for 5 and 30 minutes. `C4` omits the joint activation constraint and verifies the two feeder services independently. `P1` through `P6` are pairs with fixed and jointly optimized UC at the lower inertia cost in ascending VRE order. The higher inertia cost is that of a synchronous condenser without a flywheel, the lower one the mean of three packages with flywheels.
* For one-hour eligibility, `dispatch` fixes the plan without the joint constraint and `proof` permits any plan within a relative cost increase of 0.000001. Both test full activation at hours 18 and 42 in nominal and stressed conditions. `24h_new` uses all-day eligibility and a budget increase of 0.00002. `1h_old` also credits FFR toward the reserve requirement. The prefixes full, sep, dispatch and short denote plans with the joint activation constraint, plans without it, tests of a fixed plan and the minimum shortfall over all plans within the budget. `witness_24h_new` is a jointly deliverable all-day plan within that budget.
* `FS-T_lock` fixes feeder storage power and energy to the ECO sizes in the 20% FS-T comparison.
* `D100` and `D200` vary damping. `fine` uses an inertia increment of 0.5 instead of 2.5 MW s/Hz. `delay` designs for 100 ms. `native` uses the zero-delay comparison criterion of Badesa et al. (2020). `instant` and `zero` cross the criteria. `G_` marks the three-area cases using `uc.json` and `frozen.json`. `N2` and `N4` use two and four feeders.
* `extended.json` adds 29 January to the 20% planning case. The weights for 21 April, 7 January and 29 January are 180, 184 and 1. `ext_J-FS-D` optimizes investment and UC over the three days. `extra.json` contains 29 January alone. `lock_free_FS-D` and `lock_free_J-FS-D` fix the respective two-day investments and optimize UC again for that day with an active feeder.
* The daily archives test both designs on 366 independent regional-load days. `ECO_net` is economic operation, `heldUC` redispatches with that UC schedule fixed and `FS_reUC` optimizes UC again. In `operation_daily.csv`, status 2 denotes a solution within target and 3 denotes infeasibility.
