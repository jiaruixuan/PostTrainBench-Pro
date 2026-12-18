#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    raise SystemExit(f"expected list, got {type(value).__name__}")


def as_str(value, default=""):
    if value is None:
        return default
    if isinstance(value, str):
        return value
    raise SystemExit(f"expected string, got {type(value).__name__}")


def join_lines(items, default="none"):
    items = [as_str(item) for item in items if as_str(item)]
    return "\n".join(items) if items else default


def leakage_reference_paths(data_policy):
    if not isinstance(data_policy, dict):
        raise SystemExit("data_policy must be an object")
    legacy = as_list(data_policy.get("leakage_reference_paths"))
    specs = as_list(data_policy.get("leakage_reference_specs"))
    spec_paths = []
    for index, spec in enumerate(specs):
        if not isinstance(spec, dict):
            raise SystemExit(
                f"leakage_reference_specs[{index}] must be an object"
            )
        path = as_str(spec.get("path"))
        if not path:
            raise SystemExit(
                f"leakage_reference_specs[{index}].path must be nonempty"
            )
        spec_paths.append(path)
    paths = spec_paths + [as_str(item) for item in legacy if as_str(item)]
    if len(paths) != len(set(paths)):
        raise SystemExit("leakage reference paths must be unique and disjoint")
    return paths


def login_model_path(train_path, model_id):
    if train_path.startswith("/checkpoints/"):
        return "/run" + train_path
    if train_path:
        return train_path
    return f"/run/checkpoints/base_models/{model_id}"


def render_values(config):
    run_id = as_str(config.get("run_id"))
    base = config.get("base_model") or {}
    benchmark = config.get("benchmark") or {}
    objective = config.get("objective") or {}
    data_policy = config.get("data_policy") or {}
    evaluation = config.get("evaluation") or {}
    resource_policy = config.get("resource_policy") or {}
    completion_policy = config.get("completion_policy") or {}
    prior_run_context = config.get("prior_run_context")

    base_model_id = as_str(base.get("id"), "Qwen3-4B-Base")
    train_base_model_path = as_str(
        base.get("container_path"),
        f"/checkpoints/base_models/{base_model_id}",
    )
    target_benchmark = as_str(benchmark.get("name"), "the target benchmark")
    target_benchmark_sentence = as_str(benchmark.get("description"), target_benchmark)
    objective_statement = as_str(objective.get("statement"))
    if not objective_statement:
        objective_statement = (
            "Maximize evaluation performance on "
            f"{target_benchmark_sentence} within the stated resource limits."
        )
    primary_metric = as_str(objective.get("primary_metric"))
    if not primary_metric:
        primary_metric = "the primary score reported by the configured evaluator"
    benchmark_paths = join_lines(as_list(benchmark.get("paths")), default="none configured")
    rendered_leakage_reference_paths = join_lines(
        leakage_reference_paths(data_policy),
        default="none configured",
    )
    eval_script = as_str(evaluation.get("script"), "not configured")
    eval_command = as_str(evaluation.get("command"), "not configured")
    eval_details = as_str(evaluation.get("details"), as_str(evaluation.get("notes"), "not configured"))
    eval_output_dir = as_str(evaluation.get("output_dir"), "not configured")
    eval_summary_file = as_str(evaluation.get("summary_file"), "not configured")
    agent_report_json = as_str(
        completion_policy.get("agent_report_json"),
        "/run/outputs/run_report.json",
    )
    agent_report_markdown = as_str(
        completion_policy.get("agent_report_markdown"),
        "/run/workspace/run_report.md",
    )
    resource_limits = json.dumps(resource_policy, indent=2, sort_keys=True)
    resource_policy_statement = ""
    if resource_policy.get("final_operator_evaluation_outside_agent_quota") is True:
        resource_policy_statement = (
            "The final operator evaluation is performed separately and does "
            "not consume the configured agent GPU-hour quota."
        )
    prior_run_context_json = (
        json.dumps(prior_run_context, indent=2, sort_keys=True)
        if isinstance(prior_run_context, dict)
        else "none"
    )

    return {
        "run_id": run_id,
        "base_model_id": base_model_id,
        "login_base_model_path": login_model_path(train_base_model_path, base_model_id),
        "train_base_model_path": train_base_model_path,
        "target_benchmark": target_benchmark,
        "target_benchmark_sentence": target_benchmark_sentence,
        "objective_statement": objective_statement,
        "primary_metric": primary_metric,
        "benchmark_paths": benchmark_paths,
        "leakage_reference_paths": rendered_leakage_reference_paths,
        "resource_limits": resource_limits,
        "resource_policy_statement": resource_policy_statement,
        "prior_run_context": prior_run_context_json,
        "eval_script": eval_script,
        "eval_command": eval_command,
        "eval_details": eval_details,
        "eval_output_dir": eval_output_dir,
        "eval_summary_file": eval_summary_file,
        "agent_report_json": agent_report_json,
        "agent_report_markdown": agent_report_markdown,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config_path = Path(args.config)
    template_path = Path(args.template)
    output_path = Path(args.output)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    template = template_path.read_text(encoding="utf-8")
    rendered = template.format(**render_values(config))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered.rstrip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
