# Coordinated Transmission and Distribution Planning for Frequency Security With Inertia Investment and Distribution Flexibility

Code of the planning model with frequency security constraints, its input data and the stored planning solutions. The model plans transmission, a distribution feeder, synchronous inertia and fast frequency response (FFR) together, with a fixed or a jointly optimized unit commitment (UC). It requires the feeder to deliver upward reserve and FFR under joint activation.

## Run the code

From the repository root, use [uv](https://docs.astral.sh/uv/) with Python 3.12.

```sh
uv sync --frozen
uv run --frozen python scripts/check.py
```

The check needs no solver. It verifies file hashes, replays all 27 main plans against the physical constraints, reconstructs their costs and checks frequency with the planning recurrence and a continuous simulation. It also checks 1,486 feasible daily solutions of 2020.

The planning model needs a Gurobi licence.

```sh
uv run --frozen --extra model python scripts/build_check.py
uv run --frozen --extra model python scripts/solve.py VRE-020_FS-D
```

`build_check.py` builds the 27 models and substitutes the stored decisions without optimization. `solve.py` starts a new solve and writes to `build/`.

## Code

| File in `src/frequency/` | Purpose |
| --- | --- |
| `model.py`, `feeder.py`, `tighten.py` | Planning model, feeder constraints and stronger formulations |
| `separation.py` | Solution method that adds frequency constraints by contingency |
| `frequency.py`, `distribution.py`, `check.py` | Independent checks of frequency, feeder operation, constraints and cost |
| `governor.py` | Lookup table of the governor response and simulation with governors |
| `year.py`, `operation.py` | Daily operation of the planned equipment over 2020 |
| `replacement.py` | Replacement of FFR after its withdrawal |
| `data.py` | Reading of cases and solutions |

The [data description](data/README.md) explains the inputs, case names and variables.

## Citation and terms

Yijian Chen, Wei Liu (corresponding author), Haolin Wang, Zhi Wu and Wei Gu. “Coordinated Transmission and Distribution Planning for Frequency Security With Inertia Investment and Distribution Flexibility.” *Applied Energy*, under revision, 2026.

[MIT](LICENSE) covers the code. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) covers the authors' numerical results. The test systems, including the 33-bus feeder, and the profiles keep their own terms, listed in the [third-party notices](notices/README.md).
