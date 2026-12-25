# frontier-pinneapple

Train networks that solve physics equations, from heat and waves to electromagnetics, with one
command each. This package runs the problems and examples of
[PINNeAPPle](https://github.com/PINNeAPPle-Labs/PINNeAPPle), an open-source physics-AI framework,
installs what they need, checks every result against a reference and films it.

![A network learns the solution of Poisson's equation, next to the exact solution and the error](media/poisson.webp)

*A trained network learns a field from its equation and boundary values alone. Middle: the exact
solution, used only for the check. Right: the difference. Final error 0.03 %. This is the first
example below; the film shows its training.*

## Install

You need Linux with an NVIDIA GPU, 20 GB of free disk and
[uv](https://docs.astral.sh/uv/getting-started/installation/). No Frontier account or server is
needed.

```bash
git clone https://github.com/DimensionLab/frontier-pinneapple && cd frontier-pinneapple
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
```

No machine at hand? See
[Run it on any GPU](https://github.com/DimensionLab/frontier-sdk/blob/main/docs/run-on-any-gpu.md).

## First result

```bash
python -m frontier.frameworks run --framework pinneapple --example case-poisson-2d-two-modes --provision --out runs/poisson
```

`--provision` first installs PINNeAPPle and PyTorch. Training takes about five minutes and ends with

```text
Result
  eval/rel_l2: 0.0002511 (as expected: at most 0.000502)
Pictures and films
  runs/poisson/media/poisson-2d-two-modes-u-training.mp4
```

The number is the relative error against the exact solution. In a hurry? Add
`--set params.epochs=3000`: the result is less accurate and the training takes about a minute.

## More examples

Put the example into the same command.

| Example | What is solved | Solver | | Time |
|---|---|---|---|---|
| `case-poisson-2d-two-modes` | A steady field with two sources | trained | 2D | 5 min |
| `solve-burgers-1d` | A wave that steepens into a shock | trained | 1D in time | 5 min |
| `solve-em-wire-az` | The magnetic field of a wire | trained | 2D | 8 min |
| `case-helmholtz-3d-two-modes` | Sound in a closed box | trained | 3D | 10 min |

Each used less than 2 GB of GPU memory. Times are for one GPU, without the installation.
`python -m frontier.frameworks examples pinneapple` lists several hundred more. They include every
example script of the PINNeAPPle repository, run as published: some need an API key, a dataset or a
program that is not installed, and then the run says which.

## Use the trained model elsewhere

```bash
python examples/deploy.py runs/poisson
```

asks the exported ONNX file and an HTTP service for the field at the same points and compares the
answers. The script is short and meant to be copied.

## In the Frontier app

This is also an extension of [Frontier](https://frontier.dimensionlab.org), a commercial platform.
There every example is a template with live curves, results in 3D in the browser and runs on your
own or rented machines. Everything above works without it.

## Change it

`--set params.architecture=siren` changes the network, `--set params.n_collocation=8192` the
number of points it is trained on. [The reference](docs/reference.md) lists all settings, and says
how to run your own PINNeAPPle script. The code is in `src/frontier_pinneapple/`.

```bash
uv pip install pytest && python -m pytest tests
```

## Licence, citation, help

Apache-2.0, see [LICENSE](LICENSE). PINNeAPPle is Apache-2.0, Copyright PINNeAPPle Labs and
contributors; it is installed as published and not part of this package. In research, cite
PINNeAPPle and link this repository.
[Open an issue](https://github.com/DimensionLab/frontier-pinneapple/issues) with the command, its
output and the output of `nvidia-smi`.
