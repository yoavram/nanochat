# Large Language Models Workshop

Graduate-level course on large language model architecture and agents. Picks up where [DataSciPy](https://github.com/yoavram/DataSciPy) leaves off (vision models) and moves from simple RNNs to real (but tiny) LLMs.

Start with [`index.ipynb`](index.ipynb). It is the course landing page and notebook guide.

## Setup

This guide gets you ready to run the notebooks in VS Code. It is the same setup as [DataSciPy](https://github.com/yoavram/DataSciPy). It works on Windows (x86-64), Linux (x86-64) and Macs with Apple silicon. Intel Macs and Windows on ARM are not supported.

**What to expect.** Windows and Mac run JAX on the CPU, even if the machine has an NVIDIA card. That is enough to follow every notebook, but not to finish the long training runs, which take from minutes to hours on a GPU. The trained checkpoints can be [downloaded](#download-the-trained-checkpoints) instead.

#### Install VS Code

- Download and install from <https://code.visualstudio.com/>.
- Open **Extensions** and install **Python** and **Jupyter**, both by Microsoft.

#### Install Python

- If you do not have it, install [Python](https://www.python.org/downloads/) 3.12 or 3.13.

#### Windows only: install Git for Windows

- Download and install from <https://git-scm.com/download/win>. `minisweagent.ipynb` uses the bash that comes with it.

#### Download the course materials

- Direct download: [ZIP file](https://github.com/yoavram/nanochat/archive/refs/heads/main.zip). Unzip it and note the folder path.
- Or, with `git`: `git clone https://github.com/yoavram/nanochat.git`
- In VS Code, choose **File -> Open Folder...** and select the course folder.

#### Create a Python environment

- Open the Command Palette (Ctrl+Shift+P, or Cmd+Shift+P on a Mac) and run **Python: Create Environment**.
- Choose *venv*, then Python 3.12 or 3.13.
- When asked which dependencies to install, choose `requirements.txt`.

This can take a few minutes.

#### Linux with an NVIDIA GPU only: install the CUDA build of JAX

Open a terminal in VS Code (**Terminal -> New Terminal**, with `.venv` active) and run:

```bash
python -m pip install "jax[cuda12]==0.11.1"
```

It needs an NVIDIA driver ≥ 525; check yours with `nvidia-smi`.

#### Download the data

This step is required. In the same kind of terminal, run:

```bash
python download_data.py
```

#### Download the trained checkpoints

Do this **before the workshop**, not on the venue's Wi-Fi:

```bash
python download_data.py --checkpoints    # all trained models, 0.65 GB
python download_data.py --tokens         # the tokenised pretraining corpus, 2.08 GB
```

The second one is only for `nanochat.ipynb`. Every expensive cell in a notebook is followed by a commented-out cell that loads its published result. Skip or interrupt the expensive cell, uncomment that one, run it, and carry on. If a training run overwrote a checkpoint, it restores the published file.

`nanochat-grpo.ipynb` is a demonstration: read it with its saved outputs.

#### Open the notebooks

- Open `index.ipynb` in VS Code. It is the course landing page.
- When a notebook asks for a kernel, choose the `.venv` environment.

### Setting up from a terminal

The same thing without VS Code, with the course folder as the working directory.

macOS and Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell; in `cmd.exe`, activate with `.venv\Scripts\activate.bat`):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

Then, on any system:

```bash
python -m pip install -r requirements.txt
python download_data.py
jupyter lab
```

### Check the installation

This prints the JAX version and the device it will use: `cpu`, or `gpu` after the CUDA step.

```bash
python -c "import jax; print(jax.__version__, jax.default_backend())"
```

## Data

`python download_data.py` fetches these into `data/`:

- **TinyStories** validation split, `TinyStoriesV2-GPT4-valid.txt` (22.5 MB) — used in `RNN.ipynb`, `bpe-tokenizer.ipynb` and `nanochat.ipynb`
- **TinyStories-Instruct** validation split, `TinyStories-Instruct-valid.txt` (26.9 MB) — used in `nanochat-sft.ipynb`
- **Poker hands** (UCI, 24 MB) — used in `sets.ipynb`

Some notebooks fetch a missing file themselves, but `RNN.ipynb` and `nanochat-sft.ipynb` do not.

`nanochat-grpo.ipynb` and `minisweagent.ipynb` also need [Ollama](https://ollama.com) with a local model: `ollama pull qwen3.5:9b` (6.6 GB), or `qwen3.5:4b` (3.4 GB) if you are short on memory.

Generated checkpoints are written under `checkpoints/`, which is also where the downloaded ones go.

## Architecture

All nanochat notebooks use **pure-functional JAX** style: no Flax or Equinox. Model parameters are plain Python dicts (JAX pytrees); `forward(params, x, cos, sin, mask)` is a pure function. See [CLAUDE.md](CLAUDE.md) for developer notes.

## Credit
- RNN and GRU notebooks follow Andrej Karpathy's [blogpost about RNNs](http://karpathy.github.io/2015/05/21/rnn-effectiveness).
- nanochat notebooks follow Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat) repo.
