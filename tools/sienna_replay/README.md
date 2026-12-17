# Sienna Torque v1 replay (offline only)

`verify.py` checks the current checkout against Trial 003. `grid/run` reproduces the original 396-setting search. Neither runs on the car, sends CAN messages, nor reruns the vision model.

## Run on a Linux host

From this branch's repository root, with Nix flakes enabled:

```sh
nix develop
cd tools/sienna_replay
# Use absolute paths to all segments of ONE complete original Sienna route.
bash prepare /private/path/to/one-route--*/rlog.zst
python verify.py
STAGING_CASE=branch python metrics.py
```

Use plain `python` (3.14 on nixos-26.11) for replay with assertions enabled. The shell supplies NumPy, SciPy, Zstandard, a C++ compiler, Cap'n Proto, pkg-config, Git LFS, Ruff and ty. No device build or `uv sync` is needed. For the repo's separate project environment, `uv venv` uses `UV_PYTHON` (Python 3.12 as required by pyproject.toml). Check it with `uv python find "$UV_PYTHON"`; bare `uv python find` looks for the exact `.python-version` patch release instead. This is not a host port of the prebuilt device image.

`prepare` needs stock staging commit `09abaafb527c1085e8cf13d6da8ee446d527ef0a` in local Git history. It exports just the replay dependencies, builds `read.cc` and `extract.cc`, and decodes version-sorted rlogs into `work/`. It refuses a nonempty workspace. Keep inputs outside Git. `work` can be a symlink to an empty private directory. Use a fresh workspace for each dataset or change to the reference code. **Do not commit or upload logs, extracted signals, caches or reports.** Git preserves these tools, not your inputs.

## What is compared

- `runtime.py` supplies host adapters for messages, params, vehicle conversions and limits. `replay.py` runs the pinned controller, PID, vehicle model and Toyota limiter in recorded order. `off` is stock v1 with NNLC off, **not** the modified controller in the checkout.
- `verify.py` generates stock and Trial 003 (`grid --trial 0 1.2 0.19 0.30`), then loads the checkout's `latcontrol_torque.py` with the same dependencies. It checks exact requested and limited commands for `branch` against Trial 003, and `control` against stock. `control` changes only the fingerprint, not the recorded dynamics; it is not a fourth-generation Sienna drive.
- `screen.py` finds overlapping 3 s wheel and yaw-rate-times-speed oscillations at 0.8–1.2 Hz. `metrics.py` compares stock to `STAGING_CASE` (default `on`, requiring `python replay.py on` first). Other replay modes include `v0`, `jerk`, `start-factor` and `start-all`. The optional `fork` comparison needs `git show e00fc69c55:sunnypilot/selfdrive/controls/lib/latcontrol_torque_v0.py > work/fork_v0.py` first.

## Reproduce the original search

```sh
JOBS=4 bash grid/run  # CPU intensive; allow several GB of scratch space
```

This workflow is specific to the original 31-segment Chronos 1.1 recording. The split, six detected bursts, reference counts and score checks are intentionally recording-specific. Don't apply its rankings to another drive. Use `verify.py` and `metrics.py` for a compatible new recording instead.

1. `grid/score.py` ranks 84 coarse trials on the first two bursts and checks the selection on the later four. `checks.py` includes ordinary steering and bend comparisons.
2. `grid/refine/` evaluates medium and fine neighborhoods, locks the early selections, then checks the later results and sensitivity probes.
3. `grid/pareto/` adds 144 settings and scores all 396 without filtering on similarity to stock. `work/grid/pareto/{early,later,all}.csv` uses one-based trial IDs; `frontiers.json` uses zero-based indices. Filename parameters are jerk gain, cutoff (Hz), preview (s), and friction ramp half-width (m/s²).

The frontier minimizes mean limited burst amplitude versus slow-band command RMS, time at the rate limit, or request-to-output phase gap. These are **command** comparisons. Recorded steering, driver input, EPS feedback and model requests stay fixed. Smaller commands may sacrifice tracking; this does not validate stability, physical response delay or lane keeping.
