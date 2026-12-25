# frontier-pinneapple reference

The kinds of runs, their settings, the catalogue and the limits. Start with the
[README](../README.md).

## What a run can be

| `params.mode` | What runs | Stages |
| --- | --- | --- |
| `solve` | A PINNeAPPle problem preset (`pinneapple.list_presets()`) trained with a registry model by `pinneapple.solve(..., method="pinn")`, or solved by a classical method | prepare, train, resume, evaluate, infer, export, visualise |
| `script` | One example script of the PINNeAPPle repository, run from the repository root as its guide says | prepare, train, evaluate, visualise |
| `suite` | Many example scripts in one run | prepare, train, evaluate |
| `gallery` | Many problem presets in one run, each solved, checked, exported and shown | prepare, train, evaluate, visualise |
| `datasets` | Datasets of PINNeAPPle's registry (`pinneapple_data.datasets`) loaded, stored and shown | prepare, evaluate, visualise |

### Solve

```yaml
task: framework
framework: pinneapple
example: solve-burgers-1d          # or leave out and give params.problem
params:
  training: scaled                 # or published
  architecture: siren              # any model of pinneapple.list_models() that trains by gradient descent
  epochs: 40000                    # at most; scaled training stops when it has converged
  n_collocation: 8192
resources:
  precision: float32               # or float64
```

- **prepare** writes the problem (`data/problem.json`) and its reference solution on the
  evaluation grid (`data/reference.npz`). The reference is a closed form where one is known,
  else PINNeAPPle's classical solver for the equations it implements (Burgers, Laplace,
  Poisson), else its finite elements (`params.reference`). For any other equation
  PINNeAPPle 1.2.0 returns the solution of Laplace's equation as its classical reference;
  this extension refuses it, and the run then has no reference.
- **train** is PINNeAPPle's own training loop. The loss terms (`train/loss`,
  `train/loss_pde`, one per condition) and `train/steps_per_s` are logged while it runs,
  checkpoints are PINNeAPPle checkpoints (`pinneapple.load_checkpoint` reads them), a stop
  request ends the loop with a checkpoint, and a retry continues from the last one.
- **evaluate** reports `eval/rel_l2`, `eval/rmse`, `eval/max_abs` and `eval/r2` against the
  reference (per field when there are several) and the final loss terms.
  The run says in words what that means (`verdict` in `evaluation.json`): it matches or
  differs from the reference, meets its equations to a stated fraction of their size, or
  does not; or nothing drives the problem and a constant field solves it.
- **infer** takes `x` of shape `(N, n_coords)` or one array per coordinate name and returns
  one array per field.
- **export** writes `native` (the PINNeAPPle checkpoint), `onnx`, `torchscript` (where the
  installed PyTorch still has it) and `fields` (the evaluation grid as CSV and NPZ).
- **visualise** writes the predicted fields on the evaluation grid with the reference and
  the error beside them: an image for a problem in `x` or `x, t`, a time series for
  `x, y, t`, a volume for `x, y, z`. It also writes films under `media/` (MP4 with
  `ffmpeg` or the `imageio-ffmpeg` package, GIF without): the field while the network learns
  it, and the trained field over time or through the third axis, each with the reference and the
  absolute error beside the prediction. `params.film: false` turns them off. Where a film
  could only be written as a GIF its data is stored beside it, and
  `python -m frontier_pinneapple.film <run folder>` writes the MP4 on a machine with `ffmpeg`.

**Scaled and published training.** PINNeAPPle trains a preset in the units it is written in,
for a fixed number of steps. A preset in metres and pascals then starts at a loss of `1e20`
and learns nothing. `training: scaled`, the default here, trains the same equations in
dimensionless variables: every coordinate and field is mapped to order one, and every
equation and condition is divided by its own size, with the scales and weights of
PINNeAPPle's `condition_report`. The sizes are measured on the compiled loss before the first
step (`data/scaling.json`). PINNeAPPle still computes its residuals in physical units, and the
network's inputs and outputs stay physical in inference and in the exports. The learning rate
is lowered when the training loss stops falling, and the training ends when that no longer
helps; the reference solution plays no part in this. `training: published` trains as
PINNeAPPle does, and the run is marked as such.

**Presets that need a source.** Some presets leave the source of their equation to the caller,
and `pinneapple.solve` runs them without one: the answer is zero. The examples named `case-...`
(`params.case`) supply it and compare with the exact solution. Presets with a problem of
their own (no load, two values on one face, a load in the wrong units) say so in their
description.

Several GPUs: `resources.distribution: processes` trains with one process per GPU (PyTorch
DDP; each process samples its own collocation points, so a step sees N times the points);
`devices` runs one process over all GPUs (`torch.nn.DataParallel`).

A preset whose boundaries are named parts of a geometry (an inlet, a blade) and has no
built-in geometry does not train from its name alone; PINNeAPPle says so, and such presets
are not in the catalogue. Their example scripts are.

### Script

```yaml
task: framework
framework: pinneapple
example: quickstart-02-solve-and-compare
params:
  args: []                         # arguments of the script
  timeout_s: 3600
```

The run fetches the PINNeAPPle repository at the tag of the installed version (once per
data folder; `params.source_dir` uses a checkout instead) and runs the script unchanged.
Around it:

- a script that does not run without arguments gets the ones in `invocations.toml`, at the
  smallest size that shows the whole example, after the steps that prepare its input (another
  script of the example, a public file); `params.args` replaces them, and `params.short: true`
  adds the script's own `--smoke` or `--quick`;
- some published scripts choose their best model or epoch on the data they are scored on.
  They run as published; the example's description and the run's `script.json` carry a note
  that says which numbers are optimistic. Solve runs choose nothing on the reference: the
  training loss alone decides when they stop, they keep the last weights, and the reference
  is used only to score and to draw them;
- packages PINNeAPPle renamed are found under the name a script still imports;
- the script's console output is the run's log; lines like `epoch 200 | loss=1.2e-3` become
  metrics (`script/loss`), and the loss the script calls `backward()` on is logged as
  `train/loss` with the optimiser's step count, learning rate and steps per second, so a
  script that prints nothing still has a live curve;
- every file the script writes is kept under `outputs/` (figures and videos first, up to
  `params.max_output_mb`);
- a script that stops because an optional package is missing (`No module named ...`) is run
  again after the package is installed, when the package is one of the closed list in
  `requirements.py`; otherwise the run says which module it needs
  (`params.install_missing: false` turns this off);
- **evaluate** compares what the script produced (the numbers it printed and the JSON files
  it wrote) with the numbers the PINNeAPPle repository recorded for the example in its
  `experiment.json`: by name where the names match, else by value for numbers written with
  four or more digits (`recorded.json`; `eval/recorded_agree` of `eval/recorded`). Timings
  are listed, not judged;
- **visualise** shows arrays the script saved that are fields on a grid.

### Suite

`example: suite` runs the scripts `params.include` selects (`["*"]` by default), the
scripts of one example folder one after another and `params.workers` folders side by side,
and writes `suite.jsonl`: per script the status, time, steps trained, GPUs used and the
comparison with the recorded numbers; `suite.json` sums them per example. It is the health
report of the example catalogue on the machine it runs on. `workers: 0` uses the processors
the machine gives the run, less one. `shard: 2/4` runs the second of four parts, so several
machines can share a suite (or a gallery of presets). `side_by_side: ["examples/x/*"]` also
runs the scripts of one folder at the same time, for folders whose scripts do not need each
other; a file one of them writes is then listed with every script that ran at that moment.
`max_minutes` starts no further script after that time, so a suite ends by itself with its
files before the time of its machine is up. A script that reaches `timeout_s` and offers a short run of its own (`--smoke`, `--quick`) is
started again with it, and its row says `short`. A script that needs a key or data a run cannot get is reported as `needs`, with the reason.

### Gallery and datasets

`example: presets` solves every problem preset that trains from its name in one run:
`presets.jsonl` has one row per preset (reference used, error, time, exports), every preset
is a field sample of the run, and its films are under `media/`.

`example: datasets` loads the datasets of PINNeAPPle's registry, writes each to
`data/<id>.npz` and records in `datasets.json` the licence and reference PINNeAPPle names
for it. A dataset its loader downloads is subject to the licence of its source.

## The catalogue

`framework.toml` holds one example per script the repository's `experiment.json` files list
and one per problem preset that trains from its name. It is generated:

```sh
python -m frontier_pinneapple.catalogue --probe-presets        # where PINNeAPPle is installed
python -m frontier_pinneapple.catalogue <PINNeAPPle checkout at the version's tag>
```

`measured.json` carries what reference runs measured (expected metrics, run time, GPU) and
is merged into the examples.

## What it does not do

- PINNeAPPle's training loop has no callback. The extension observes the loss by wrapping
  `pinneapple_physics.compile_problem` for the duration of a solve; with a PINNeAPPle that
  trains differently the curve is logged after the solve instead of during it.
- Training continues from a checkpoint with the network's weights and a fresh optimiser
  state (PINNeAPPle creates its optimiser inside the solve).
- An example script decides itself whether it uses a GPU, what it exports and which data it
  downloads. Scripts that need a program Frontier does not ship (OpenFOAM, CalculiX,
  Blender, FEniCS, MuJoCo) or an API key fail the way they do in the repository, and the
  run says which line stopped them.
- No MPI, no multi-node.
