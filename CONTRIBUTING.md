# Contributing

## Run the tests

```bash
python3 -m unittest discover -s tests
```

The suite needs bash 4.4+ and python 3.10+; it does **not** need a GPU, Slurm or a
container runtime. Tests that exercise a launch path put fake `srun`,
`singularity`, `systemctl` and `loginctl` binaries on `PATH` and read back the
argv they were handed.

One test class reads benchmarks from `../datasets`; it skips itself when the data
has not been fetched (`python3 tools/fetch_datasets.py --dest ..`).

## Where a fact belongs

This repository keeps one fact in one place, and most review comments are about
that rule. Before adding a setting, decide which of these it is:

| The fact | Its home |
|---|---|
| A deployment detail (paths, partition, image, mounts, network) | a site file (`docs/site-config.md`) or a `PT_*` variable (`docs/environment-variables.md`) |
| What a score means (prompt, sampling, output limits, metric) | code and a test that pins it |
| How a step is submitted or a container started | `lib/backends/` only |
| A benchmark input | `datasets/manifest.json`, with a sha256 |
| A behaviour that must not regress | a test in `tests/`, preferably one that runs the code |

Two tests fail on purpose when that slips: `test_scheduler_seam.py` rejects
scheduler syntax outside `lib/backends/scheduler.sh`, and `test_site_config.py`
rejects protocol fields in a site file.

## Style

- Python: standard library only in `bin/`, `lib/` and `tools/`; type hints where
  they help a reader; no new dependencies without a discussion.
- Shell: `set -euo pipefail`, quote expansions, prefer a small function to a
  long `case`.
- Comments explain *why*, especially where the code looks odd because of an
  incident. Do not restate what the next line does.

## Commits

One change per commit, with a message that says what was wrong and what the code
does about it. If a commit changes behaviour, say which test moves with it.
