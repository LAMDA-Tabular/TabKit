# Installation

TabKit requires **Python 3.12+** and **PyTorch 2.9+**. If your environment is ready, install from [PyPI](#install-from-pypi) or [source](#install-from-source).

## Create an environment

We recommend [uv](https://docs.astral.sh/uv/getting-started/installation/). The `--seed` option includes pip for the commands in these guides.

```bash
uv venv --python 3.13 --seed
source .venv/bin/activate
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

<details>
<summary>Use venv or Conda instead</summary>

With Python 3.12+ already installed, use the standard library's `venv` module.

```bash
python -m venv .venv
source .venv/bin/activate
```

Or create a Conda environment with pip.

```bash
conda create -n tabkit python=3.13 pip
conda activate tabkit
```

</details>

## Choose a PyTorch build

TabKit installs PyTorch automatically. If you need a specific build, install it first.

- **NVIDIA GPU** — Select your OS, Pip and the appropriate CUDA version in the [PyTorch installer](https://pytorch.org/get-started/locally/). Run the generated command in your active environment.
- **CPU only** — On Linux or Windows, use the CPU wheel index.

```bash
python -m pip install 'torch>=2.9' --index-url https://download.pytorch.org/whl/cpu
```

## Install from PyPI

Install TabKit from [`tfmkit`](https://pypi.org/project/tfmkit/) and use `import tabkit as tk`. The PyPI project named `tabkit` is unrelated.

```bash
python -m pip install tfmkit
```

For the [Quickstart](quickstart.md), include the Kumo and Lattice [extras](models.md). You can replace `python -m pip` with `uv pip` in either command.

```bash
python -m pip install 'tfmkit[kumo,lattice]'
```

You can also install [`tabkit-tfm`](https://pypi.org/project/tabkit-tfm/) with the same extras. This metapackage installs the matching version of `tfmkit`. Use `import tabkit as tk` with either name.

## Install from source

An editable install lets you change the Python code and rerun the examples without reinstalling.

```bash
git clone https://github.com/LAMDA-Tabular/TabKit.git
cd TabKit
python -m pip install -e '.[kumo,lattice]'
```

| Task | Setup from the repository root |
|---|---|
| [Run the tests](../CONTRIBUTING.md#local-checks) | `python -m pip install -e '.[test]'` |
| [Use SMOTE in a balanced context](extensions/imbalanced-classification.md#optional-smote) | `python -m pip install -e '.[smote]'` |
| [Pretrain with Kumo or TabICLv2 priors](develop-a-model.md) | `python -m pip install -e '.[pretrain]'` |
| Run a benchmark | Follow the setup for [TabArena](../benchmarks/tabarena/README.md#run-a-benchmark), [BeyondArena](../benchmarks/tabarena/README.md#beyondarena) or [TALENT](../benchmarks/talent/README.md#run-the-examples). |

## Verify the installation

```bash
python -m tabkit --version
python -m tabkit list-models
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

These commands show the installed TabKit version, list models without downloading weights and check the PyTorch version and CUDA availability. On CPU, expect `False` for CUDA.
