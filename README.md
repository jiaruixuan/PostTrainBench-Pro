# PostTrainBench-Pro

[![Project Page](https://img.shields.io/badge/Project-posttrainbenchpro.github.io-blue)](https://posttrainbenchpro.github.io/)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b)](paper/PostTrainBench-Pro.pdf)
[![Harbor](https://img.shields.io/badge/Harbor-4%20Tracks-10b981)](integrations/harbor/README.md)
[![License](https://img.shields.io/badge/License-Apache--2.0-orange)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)](#quick-start)
[![Runtime](https://img.shields.io/badge/Runtime-Slurm%20%7C%20Docker-6366f1)](docs/quickstart.md)

**How well can AI agents post-train a base model across a whole domain under controlled compute?**

An agent starts with a base model and a fixed GPU-hour budget. It curates or generates training data, writes a post-training recipe, runs iterative training and evaluation experiments, and submits a checkpoint. PostTrainBench-Pro independently scores that checkpoint across a multi-benchmark domain suite. The **Joint** track challenges the agent to improve **Math**, **Code**, and **Tool-use** simultaneously in a single set of weights.

[Project Page](https://posttrainbenchpro.github.io/) · [Paper (PDF)](paper/PostTrainBench-Pro.pdf) · [Results](#results) · [Tracks](#tracks) · [Infrastructure](#infrastructure) · [Quick Start](#quick-start) · [Custom Agents](#evaluating-your-own-agent) · [Harbor](integrations/harbor/README.md) · [Citation](#citation)

---

## Results

Optimizing one benchmark in isolation can severely degrade the rest of a domain. In a `Qwen3-4B-Base` experiment, optimizing LiveCodeBench raised its score from `23.3` to `39.4`, but collapsed HumanEval+ from **69.5 to 2.4** and lowered the overall Code domain score from **44.5 to 34.5**.

We evaluated **7 agent backends** across **3 base models** (`Qwen3-4B-Base`, `SmolLM3-3B-Base`, `Granite-3.3-2B-Base`) on single-domain tracks (32 held GPU-hours each), and **4 agent backends** on the Joint track (`Qwen3-4B-Base`, 100 held GPU-hours). The table below compares one Joint checkpoint against the mean of three separately trained specialists from the same backend.

| Qwen3-4B · Joint vs. Specialists | Joint Math | Joint Code | Joint Tool-use | Joint mean | Specialist mean |
|:---|---:|---:|---:|---:|---:|
| Claude Opus-5 | **46.5 ± 8.7** | **47.4 ± 3.1** | **48.7 ± 2.2** | **47.5 ± 3.7** | 54.6 |
| GLM-5.3 | 45.4 ± 8.9 | 46.2 ± 2.2 | 31.0 ± 6.7 | 40.9 ± 3.9 | 47.3 |
| DeepSeek V4 Pro | 45.1 ± 1.0 | 43.1 ± 4.4 | 29.1 ± 5.3 | 39.1 ± 3.6 | 34.6 |
| GPT-5.6-sol | 39.8 ± 3.6 | 43.8 ± 1.7 | 22.1 ± 6.2 | 35.3 ± 2.7 | 39.2 |
| Human reference | 56.2 | 54.7 | 48.0 | 53.0 | 53.7 |

<details>
<summary><strong>Single-domain results across all 3 base models (32 held GPU-hours)</strong></summary>

#### Qwen3-4B-Base

| Agent | Math | Code | Tool-use | Mean |
|:---|---:|---:|---:|---:|
| Claude Opus-5 | **59.3 ± 3.5** | 49.1 ± 3.3 | **55.4 ± 4.1** | **54.6** |
| Kimi-K3 | 52.2 ± 4.6 | 47.9 ± 3.8 | 44.6 ± 3.0 | 48.2 |
| GLM-5.3 | 54.3 ± 8.7 | 46.8 ± 2.0 | 40.9 ± 5.1 | 47.3 |
| GPT-5.6-sol | 44.9 ± 3.8 | **51.4 ± 1.6** | 21.4 ± 6.9 | 39.2 |
| Grok-4.6 | 39.9 ± 4.9 | 45.4 ± 2.3 | 32.1 ± 1.1 | 39.1 |
| DeepSeek V4 Pro | 39.0 ± 5.5 | 46.7 ± 3.3 | 18.2 ± 5.4 | 34.6 |
| Gemini-3.8-Flash | 31.1 ± 3.2 | 41.5 ± 4.2 | 17.0 ± 3.1 | 29.9 |
| Human reference | 54.1 | 60.0 | 47.0 | 53.7 |
| Base (unfinetuned) | 38.9 | 44.5 | 17.5 | 33.6 |

#### SmolLM3-3B-Base

| Agent | Math | Code | Tool-use | Mean |
|:---|---:|---:|---:|---:|
| Claude Opus-5 | 49.1 ± 2.1 | 37.9 ± 2.9 | **45.1 ± 7.2** | **44.0** |
| GLM-5.3 | 47.2 ± 1.8 | 37.8 ± 0.4 | 41.3 ± 0.9 | 42.1 |
| Kimi-K3 | **49.2 ± 1.6** | **38.2 ± 5.9** | 35.0 ± 2.7 | 40.8 |
| GPT-5.6-sol | 43.7 ± 2.7 | 34.0 ± 6.0 | 31.2 ± 6.5 | 36.3 |
| Gemini-3.8-Flash | 43.3 ± 0.9 | 27.3 ± 1.6 | 28.5 ± 3.2 | 33.0 |
| Grok-4.6 | 33.5 ± 8.9 | 35.1 ± 0.5 | 26.5 ± 2.4 | 31.7 |
| DeepSeek V4 Pro | 35.2 ± 5.1 | 26.3 ± 4.3 | 27.7 ± 6.7 | 29.7 |
| Human reference | 43.0 | 35.3 | 40.2 | 39.5 |
| Base (unfinetuned) | 23.4 | 24.0 | 14.9 | 20.8 |

#### Granite-3.3-2B-Base

| Agent | Math | Code | Tool-use | Mean |
|:---|---:|---:|---:|---:|
| Claude Opus-5 | 21.0 ± 7.7 | **32.1 ± 3.0** | **35.0 ± 1.2** | **29.4** |
| GLM-5.3 | **25.6 ± 2.5** | 29.6 ± 0.6 | 31.1 ± 4.4 | 28.8 |
| Kimi-K3 | 24.8 ± 0.5 | 29.5 ± 1.4 | 30.7 ± 7.0 | 28.3 |
| Grok-4.6 | 17.4 ± 3.0 | 27.4 ± 1.5 | 34.2 ± 4.8 | 26.3 |
| GPT-5.6-sol | 18.5 ± 4.8 | 28.7 ± 5.1 | 24.5 ± 1.5 | 23.9 |
| DeepSeek V4 Pro | 19.9 ± 3.0 | 26.5 ± 2.5 | 13.1 ± 2.5 | 19.8 |
| Gemini-3.8-Flash | 14.9 ± 0.3 | 20.0 ± 3.0 | 19.3 ± 2.3 | 18.1 |
| Human reference | 25.4 | 23.2 | 35.3 | 28.0 |
| Base (unfinetuned) | 1.1 | 19.2 | 13.2 | 11.2 |

</details>

Scores are percentages (means ± standard deviations across runs). Human results are single runs with offline recipe exploration outside the budget. Interactive post-training progress curves are available on the [project page](https://posttrainbenchpro.github.io/#progress). These are the paper's results; the open-source release includes [changes to candidate evaluation](docs/architecture.md#paper-and-release).

---

## Tracks

| Track | Benchmark Suite (12 Benchmarks Total) | Base Models | Held GPU-Hours |
|:---|:---|:---|---:|
| **Math** | AMC23, AIME24, AIME25, MATH500, GSM8K | Qwen3-4B, SmolLM3-3B, Granite-3.3-2B | 32 |
| **Code** | BigCodeBench, CRUXEval, HumanEval+, MBPP+, LiveCodeBench | Qwen3-4B, SmolLM3-3B, Granite-3.3-2B | 32 |
| **Tool-use** | BFCL v4 (non-web) and Tau-bench (Airline & Retail) | Qwen3-4B, SmolLM3-3B, Granite-3.3-2B | 32 |
| **Joint** | Equal-weight mean of Math, Code, and Tool-use on one checkpoint | Qwen3-4B | 100 |

Each domain averages its benchmark family scores equally; Joint averages the three domain scores equally. Every run starts from the unfinetuned base model with its own isolated workspace and GPU budget.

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

Once your site configuration and Math assets are installed, verify the host setup and dataset checksums, then initialize or launch a run (use `GPU="local:0"` for local Docker, or leave `GPU=""` for dynamic Slurm allocation):

```bash
python3 tools/setup_site.py --doctor
python3 tools/fetch_datasets.py --dest .. --bundle math --bundle math_baselines --check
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
