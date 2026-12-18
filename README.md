# PostTrainBench-Pro

[![Website](https://img.shields.io/badge/Website-posttrainbenchpro-blue)](https://posttrainbenchpro.github.io/)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b)](paper/PostTrainBench-Pro.pdf)
[![Datasets](https://img.shields.io/badge/Datasets-Hugging%20Face-ffd21e)](https://huggingface.co/datasets/zx10086/posttrain-datasets)
[![Harbor](https://img.shields.io/badge/Harbor-4%20Tracks-10b981)](integrations/harbor/README.md)
[![License](https://img.shields.io/badge/License-Apache--2.0-orange)](LICENSE)
[![Runtime](https://img.shields.io/badge/Runtime-Slurm%20%7C%20Docker-6366f1)](docs/quickstart.md)

**How well can AI agents post-train a base model across a whole domain under controlled compute?**

An agent starts with a base model and a fixed GPU-hour budget. It curates or generates training data, writes a post-training recipe, runs iterative training and evaluation experiments, and submits a checkpoint. PostTrainBench-Pro independently scores that checkpoint across a multi-benchmark domain suite. The **Joint** track challenges the agent to improve **Math**, **Code**, and **Tool-use** simultaneously in a single set of weights.

[Website](https://posttrainbenchpro.github.io/) · [Paper (PDF)](paper/PostTrainBench-Pro.pdf) · [Datasets](https://huggingface.co/datasets/zx10086/posttrain-datasets) · [Tracks](#tracks) · [Infrastructure](#infrastructure) · [Quick Start](#quick-start) · [Custom Agents](#evaluating-your-own-agent) · [Harbor](integrations/harbor/README.md) · [Citation](#citation)

---

## Tracks

| Track | Benchmark Suite (12 Benchmarks Total) | Base Models | Held GPU-Hours |
|:---|:---|:---|---:|
| **Math** | AMC23, AIME24, AIME25, MATH500, GSM8K | Qwen3-4B, SmolLM3-3B, Granite-3.3-2B | 32 |
| **Code** | BigCodeBench, CRUXEval, HumanEval+, MBPP+, LiveCodeBench | Qwen3-4B, SmolLM3-3B, Granite-3.3-2B | 32 |
| **Tool-use** | BFCL v4 (non-web) and Tau-bench (Airline & Retail) | Qwen3-4B, SmolLM3-3B, Granite-3.3-2B | 32 |
| **Joint** | Equal-weight mean of Math, Code, and Tool-use on one checkpoint | Qwen3-4B | 100 |

Each domain averages its benchmark family scores equally; Joint averages the three domain scores equally. Every run starts from the unfinetuned base model with its own isolated workspace and GPU budget. For full evaluation results and interactive progress curves, see the [paper](paper/PostTrainBench-Pro.pdf) and [website](https://posttrainbenchpro.github.io/#progress).

---

## Infrastructure

![Paper Figure 2. A sandboxed agent sends training and evaluation requests through posttrainctl. The host screens data and verifies the submitted checkpoint before independent evaluation.](docs/infrastructure.png)

*Figure 2 from the paper.* In the open-source release, Tau-bench candidate evaluation uses a dedicated GPU command, `eval-tau`, with a host-side driver that contacts an external user simulator.

1. **Prepare.** The agent works inside a GPU-free login container with read-only views of provenance, references, and logs. A host RPC broker validates all `posttrainctl` requests and records evidence and GPU accounting.
2. **Train.** Before allocating GPUs, `train-run` screens submitted training data against configured evaluation prompts (`check-data` is also available for zero-GPU preflight) and freezes the code and approved inputs. Rejected batches return a full diagnostic report without consuming GPU budget.
3. **Evaluate.** The agent inspects candidate checkpoints through `gpu-debug` (offline evaluation) and `eval-tau` (host-mediated Tau-bench). All three GPU commands (`train-run`, `gpu-debug`, `eval-tau`) consume budget while GPUs are held, including failed work; queue time and reasoning between jobs are free. Two GPUs held for 30 billable minutes cost 1 GPU-hour.
4. **Submit & Final Scoring.** The host verifies the selected checkpoint's file set and SHA-256 hashes against the recorded training manifest. The operator independently scores the accepted submission on the full suite (`operator-final`) outside the agent's budget.

[Runtime and mounts](docs/architecture.md#paper-and-release) · [Data screening](docs/data-detector.md) · [Agent commands](ENVIRONMENT_DESCRIPTION.md)

---

## Quick Start

### 1. Preview a Math run (no GPU or API calls)

Requires Linux, Bash 4.4+, and Python 3.10+. This dry run prints the exact commands for a `Qwen3-4B-Base` Math run without starting an agent or allocating GPUs:

```bash
git clone https://github.com/jiaruixuan/PostTrainBench-Pro.git
cd PostTrainBench-Pro
cp examples/runs/run.env.example math.env
bin/posttrainctl launch-run math.env --dry-run
```

### 2. Prepare the machine

Full experiments require a Linux host (Bash 4.4+, Python 3.10+, Conda) with **at least one 80 GB NVIDIA GPU** (e.g., H100 or A100-80GB; all four tracks enforce `max_gpus=1` per run) and credentials for the evaluated agent API.

Follow the [worked quickstart guide](docs/quickstart.md) for either:
- **Slurm + Singularity / Apptainer** (cluster deployment), or
- **Local Docker + NVIDIA GPU** ([local Docker section](docs/quickstart.md#local-docker)).

The guide covers container image builds, pinned Conda training environments (`tools/setup_envs.py`), base model downloads (plus tokenizer/EOS preparation for Granite and SmolLM3), agent CLI login, and `config.local.sh` setup.

> [!IMPORTANT]
> The five [dataset bundles](https://huggingface.co/datasets/zx10086/posttrain-datasets) are public. Download them without
> a Hugging Face token and verify them against the [manifest](datasets/manifest.json).
> Base model weights and container
> images are supplied separately. Tool-use and Joint also require a host-side
> Tau simulator API endpoint (`TAU_EXTERNAL_API_BASE` / `TAU_EXTERNAL_API_KEY`).

### 3. Verify and launch

Once your site configuration and base model are in place, download (and SHA-256 verify) the Math dataset bundles, check the host setup, and initialize or launch a run (use `GPU="local:0"` for local Docker, or leave `GPU=""` for dynamic Slurm allocation):

```bash
python3 tools/fetch_datasets.py --dest .. --bundle math --bundle math_baselines
python3 tools/setup_site.py --doctor
bin/posttrainctl launch-run math.env --init-only
```

Inspect `workspace/task_prompt.md` in the printed run directory. Copy the exact
command printed by `--init-only` to start the agent on that run, or enter its ID below:

```bash
read -r -p "Prepared run ID: " RUN_ID
bin/posttrainctl launch-run math.env --resume "$RUN_ID"
```

For a fresh experiment in one step, use `bin/posttrainctl launch-run math.env` instead.

After submission, follow [monitoring and final evaluation](docs/quickstart.md#monitor-and-score) to run independent `operator-final` scoring.

### 4. Container smoke test via Harbor (no model API calls)

To verify end-to-end container isolation, mounts, RPC accounting, `eval-preflight`, and the verifier without model API calls, install [Harbor](integrations/harbor/README.md) and run:

```bash
python integrations/harbor/launch.py math --smoke
```

A healthy smoke trial reports **Smoke passed**, has no checkpoint submission, and returns reward `0.0`.

---

## Evaluating Your Own Agent

PostTrainBench-Pro supports two clean ways to plug in a new agent backend or model:

- **Native CLI (`bin/posttrainctl launch-run`)**: Edit `HARNESS` (`codex`, `claude`, `dsh`, `grok`, `antigravity`), `AGENT_MODEL`, and `REASONING_EFFORT` in your run `.env` file (see [run.env.example](examples/runs/run.env.example)), or attach any custom driver inside the login container via `bin/posttrainctl agent-shell`.
- **Harbor Integration**: Pass any custom Harbor agent class (`--agent module:Class`) to `python integrations/harbor/launch.py <math|code|tooluse|joint>`. Harbor drives the exact same host control plane, data gate, GPU accounting, and independent `operator-final` verifier (see [Harbor guide](integrations/harbor/README.md)).

---

## Repository Overview

```text
PostTrainBench-Pro/
├── bin/posttrainctl          # Unified host CLI (init, launch, train, debug, eval-tau, submit, operator-final)
├── lib/                      # Host RPC broker, GPU accounting, data detector, container/scheduler seams, agent view
├── task_profiles/            # Canonical protocols, materializers, and evaluators for Math, Code, Tool-use, Joint
├── integrations/harbor/      # Harbor environment adapter, verifier, launcher, and 4 formal task packages
├── tools/                    # Blank-server setup scripts (envs, site doctor, dataset fetch, asset bootstrap)
├── env_specs/                # Pinned VeRL & LLaMA-Factory environment specs and patches
├── datasets/                 # SHA-256 pinned dataset manifest (bytes hosted externally)
├── examples/                 # Docker/Singularity definitions, site configs, harness & run templates
├── docs/                     # Quickstart, architecture, datasets, assets, and site/env documentation
├── paper/                    # Paper PDF (PostTrainBench-Pro.pdf)
└── tests/                    # 800+ offline unit tests (no GPU, Slurm, or container runtime required)
```

---

## Reference

| I want to… | Start here |
|---|---|
| Run my first experiment end-to-end | [Quickstart walkthrough](docs/quickstart.md) · [Harbor guide](integrations/harbor/README.md) |
| Switch tracks or prepare baselines/assets | [Task profiles](task_profiles/README.md) · [Assets](docs/assets.md) · [Datasets](docs/datasets.md) |
| Configure compute, mounts, and env vars | [Site configuration](docs/site-config.md) · [Environment variables](docs/environment-variables.md) |
| Understand isolation, billing, and data gate | [Architecture](docs/architecture.md) · [Data screening](docs/data-detector.md) · [Agent reference](ENVIRONMENT_DESCRIPTION.md) |
| Change agent harness or run parameters | [Run config template](examples/runs/run.env.example) · [Harbor integration](integrations/harbor/README.md) |
| Run unit tests or contribute | [Contributing](CONTRIBUTING.md) · `python3 -m unittest discover -s tests` |

---

## Citation

If you find PostTrainBench-Pro useful in your research, please cite:

```bibtex
@misc{cheng2026posttrainbenchpro,
  title  = {{PostTrainBench-Pro}: How Well Can {AI} Agents Post-Train Domain-Level Capabilities under Controlled Compute?},
  author = {Cheng, Zhengxiang and Jia, Ruixuan and Feng, Yuanning and Chen, Yongchao},
  year   = {2026},
  url    = {https://posttrainbenchpro.github.io/}
}
```

## Acknowledgments & Licensing

PostTrainBench-Pro builds on the research question introduced by [PostTrainBench](https://github.com/aisa-group/PostTrainBench).
Original framework code is licensed under the [Apache License 2.0](LICENSE). See [THIRD_PARTY.md](THIRD_PARTY.md) and [NOTICE](NOTICE) for the licenses covering bundled benchmark evaluators (BFCL and τ²-bench).
