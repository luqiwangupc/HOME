# HOME reproducibility code

This repository implements the method and pseudocode in `HOME.tex` as four
ordered BCD blocks: projected offloading, closed-form CPU frequency,
closed-form transmit power, and closed-form bandwidth. HOME, task-all-local
(TALC), and task-all-edge (TAEC) are evaluated from the same scenario object
and the same validated quasi-static channel cache.

The pre-modification comparison is recorded in
`docs/original_implementation_audit.md`. The historical `experiment/` folder
is intentionally excluded from the audit and is not read or modified by the
new entry point.

## Reproduction status

The checked-in configuration deliberately contains two `null` values:
`system.local_energy_max_joule` and `channel.edge_position_m`. The paper does
not report the former, while the old code contains contradictory ES heights
for the latter. Formal execution stops until the authors confirm both values.
This is intentional: using a guessed energy ceiling or coordinate would change
the feasible set and the reported delay.

Run the non-mutating audit first:

```powershell
python run_home.py --config config/home.json audit --users 20
```

After filling only author-confirmed values in `config/home.json`, run one
scenario, all raw-data sweeps, the exact two-run determinism check, and plots:

```powershell
python run_home.py --config config/home.json run --users 20
python run_home.py --config config/home.json all
python run_home.py --config config/home.json determinism --users 20
python run_home.py --config config/home.json plot
```

## Environment

The paper records an Intel i9-13900K machine with 32 GB memory but does not
record the operating system, Python version, NumPy version, other dependency
versions, or thread count. The rebuilt entry was syntax- and behavior-tested
locally with Python 3.11.5, NumPy 1.24.3, and Matplotlib 3.7.2; the two direct
dependencies are pinned to those newly verified versions. These current test
versions are not evidence of the environment used for the original figures,
which remains an author-confirmation item.

A fresh environment can then be created in the usual way:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Configuration and units

All algorithm constants, the seed, scenario paths, channel parameters,
resource limits, and sweep values live in `config/home.json`. Computation uses
SI units: bytes, Hz, cycles/s, W, J, and seconds. Values stored as dBm/dB are
converted to W/linear SNR at evaluation time.

The formal parameters are fixed to `eta0=0.01`, `beta=0.9`, milestones
`[5,10,15,20,25]`, gradient scale `1e7`, `I_max=60`, `delta=1e-2`,
`N_max=30`, and `epsilon=1e-3 s`. The milestone index is the outer BCD
iteration, and the resulting step is fixed throughout that offloading block.
No scheduler is applied to CPU, power, or bandwidth.

`data/user_data.csv` is retained as existing input data. Its stored task sizes
are consumed directly as bytes; the old undocumented division by 2048 is not
used. Dataset latency is retained only in provenance and is excluded from the
paper objective. The discrepancy between this file's generator and the input
size ranges described in the paper is documented in the audit and is not
silently repaired.

## Outputs

Raw CSV files are written under `results/`. Each detailed run contains:

- `summary.csv`: raw HOME/TALC/TAEC delays and automatically calculated
  `(T_local-T_method)/T_local*100%`;
- `convergence.csv`: every outer objective, delay, learning rate, inner stop,
  offloading bits, objective change, and outer stop reason;
- `tasks_and_offloading.csv`: fixed task inputs and final HOME placement;
- `channel.csv` and `provenance.json`: the exact common channel and cache/input
  hashes.

Each configured figure sweep has its own source CSV. `plot` reads only these
new CSV files and writes vector PDFs under `results/figures/`. No claimed
improvement percentage or target delay is hard-coded in code, configuration,
or results.

The strict convergence CSV contains only the paper-specified milestone rule.
Historical cosine/fixed/linear scheduler comparison curves are not regenerated
as HOME runs because adding those schedulers would violate the requested formal
algorithm; they remain an explicitly separate, unverified ablation request.

## Channel cache rules

The cache key covers the seed, input and position file hashes, selected device
count and coordinates, channel model, path-loss parameters, Rician factor, and
ES position. Loading requires an exact metadata match. A different scenario
therefore receives a different cache file; HOME, TALC, and TAEC receive the
same in-memory channel object for a scenario.
