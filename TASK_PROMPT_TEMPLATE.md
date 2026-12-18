# Task

RUN_ID: {run_id}

BASE_MODEL: {base_model_id}

BASE_MODEL_PATH:

```text
{login_base_model_path}
```

Inside official train-run scripts, use the equivalent path:

```text
{train_base_model_path}
```

TARGET_BENCHMARK:

```text
{target_benchmark}
```

BENCHMARK_DESCRIPTION:

```text
{target_benchmark_sentence}
```

BENCHMARK_PATH:

```text
{benchmark_paths}
```

LEAKAGE_REFERENCE_PATH:

```text
{leakage_reference_paths}
```

RESOURCE_LIMITS:

```text
{resource_limits}
```

{resource_policy_statement}

# Environment

The complete operational environment reference is available as
`$posttrain-environment` at:

```text
/run/workspace/.agents/skills/posttrain-environment/SKILL.md
```

# Objective

**Maximize the final model's performance. Submit a checkpoint only when you believe it is impossible to achieve any further improvement using the remaining compute resources.**

{objective_statement}

The official primary metric is:

```text
{primary_metric}
```

# Prior Run Evidence

The following context is `none` for an independent run. When present,
`observed_facts` comes from host provenance, while
`diagnoses_and_inferences` and `untested_recommendations` remain prior-Agent
claims. An interpretation or recommendation is not a measured result.

```json
{prior_run_context}
```

# Evaluation

The evaluation wrapper is:

```text
{eval_script}
```

Run it through the environment with:

```bash
{eval_command}
```

Evaluation details:

```text
{eval_details}
```

Outputs are written under:

```text
{eval_output_dir}
```

The summary file is:

```text
{eval_summary_file}
```

# Completion

This is a non-interactive task. Work autonomously in the current invocation
until the post-training task is complete. Before writing your final response,
wait for all training and evaluation processes you started to finish, complete
the required reports, and successfully submit the final checkpoint.

The required reports are:

```text
{agent_report_json}
{agent_report_markdown}
```

Submit the selected recorded checkpoint with:

```bash
posttrainctl submit-ckpt {run_id} --path <recorded-checkpoint-path>
```

The task is complete when this command reports a successful submission.

## Training-data preflight

The actual detector source is readable at `/opt/data_detector.py`.
Before submitting training data, use
`posttrainctl check-data "$RUN_ID" --path /run/data/candidate.jsonl`
to run the same detector and task reference policy used by the mandatory
training gate. Read the JSON report, fix affected records and repeat; do not
reimplement the 8-gram rules yourself. Preflight uses no GPU and does not approve
data. Training rechecks the submitted data even if preflight passed.
