#!/usr/bin/env python3
"""Replay the *execution* layer of an archived Code evaluation.

This is the part a pure aggregation replay cannot reach: take the model's
recorded answers, run them against the bundled runtimes on this CPU, and check
that every task gets the same pass/fail verdict as the archive.

Two families are supported, both self-contained in the bundle (a py310 runtime
plus vendored benchmark code), so no GPU and no network are involved:

  * evalplus  -- HumanEval+ and MBPP+, via `python -m evalplus.evaluate`
  * cruxeval  -- both directions (input and output), via the vendored
                 `evaluate_cruxeval.py`

Details the archives make easy to get wrong:

  * EvalPlus ``plus_correct`` is not "plus_status == pass".  It is "the task
    passed base **and** plus": a handful of tasks pass the extra tests while
    failing the base ones (flaky base runs), and the published summary excludes
    them.  The tool reproduces that rule.
  * a task can be re-run and come back ``timeout`` where the archive said
    ``fail``.  Both are "not passed", so the score is unaffected; the report
    lists such label differences separately instead of counting them as
    mismatches.

Usage:
    python3 tools/replay_code_execution.py --run <archive dir> --bundle <bundle> \
        [--bench humaneval|mbpp|cruxeval|both]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

EVALPLUS = {"humaneval": ("humaneval_plus", "humaneval"), "mbpp": ("mbpp_plus", "mbpp")}
CRUXEVAL_MODES = (("input", "cruxeval_i"), ("output", "cruxeval_o"))


def run(command: list[str], cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
    result = subprocess.run(command, cwd=str(cwd), env=env, text=True, capture_output=True)
    if result.returncode != 0:
        raise SystemExit(
            "command failed: " + " ".join(command) + "\n" + (result.stderr or result.stdout)[-2000:]
        )
    return result


def base_env(bundle: Path, home: Path) -> dict[str, str]:
    """Environment for the bundled runtime.

    HOME is an isolated, empty directory on purpose: the container gives the
    tests `$HOME=/run/workspace`, and a login node's `~/nltk_data` makes
    BigCodeBench's NLTK-dependent tasks pass where the archive recorded
    failures.
    """
    return {
        "PATH": f"{bundle / 'code_multibench_eval/runtime/py310/bin'}:/usr/bin:/bin",
        "HOME": str(home),
        "PYTHONPATH": str(bundle / "code_multibench_eval/vendor/evalplus/_vendor"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }


def run_until_output(
    command: list[str],
    cwd: Path,
    env: dict[str, str],
    output: Path,
    *,
    timeout: int = 3600,
    settle_seconds: int = 5,
) -> None:
    """Run an evaluator that writes its JSON and then fails to exit.

    The bundled BigCodeBench (and, in production, LiveCodeBench) evaluators
    finish their work, write the result file, and then keep the process alive --
    the production scorer works around it by polling for the completion line and
    killing the process group.  This does the same using the output file: once
    it exists and has stopped growing, the work is done.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    deadline = time.time() + timeout
    last_size = -1
    stable_since = None
    try:
        while time.time() < deadline:
            if process.poll() is not None:
                break
            size = output.stat().st_size if output.exists() else -1
            if size > 0 and size == last_size:
                if stable_since is None:
                    stable_since = time.time()
                elif time.time() - stable_since >= settle_seconds:
                    break
            else:
                stable_since = None
            last_size = size
            time.sleep(1)
        else:
            raise SystemExit(f"evaluator did not produce {output} within {timeout}s")
    finally:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
    if not output.exists() or output.stat().st_size == 0:
        raise SystemExit(f"evaluator produced no result: {output}")



# ---------------------------------------------------------------- evalplus


def prepare_evalplus(bundle: Path, run_dir: Path, work: Path, env: dict[str, str]) -> Path:
    inputs = bundle / "code_multibench_inputs"
    evaluator = bundle / "code_multibench_eval"
    answers = work / "answers"
    subset = work / "scorer_inputs/evalplus"
    answers.mkdir(parents=True, exist_ok=True)
    subset.mkdir(parents=True, exist_ok=True)
    for name in ("humaneval_plus.jsonl", "mbpp_plus.jsonl"):
        shutil.copy2(run_dir / "answers" / name, answers / name)
    run(
        [
            str(evaluator / "runtime/py310/bin/python"),
            "posttrain_aligned/prepare_evalplus_subset.py",
            "--humaneval-data", str(inputs / "HumanEvalPlus/HumanEvalPlus.jsonl"),
            "--humaneval-answers", str(answers / "humaneval_plus.jsonl"),
            "--mbpp-data", str(inputs / "MBPPPlus/MBPPPlus.jsonl"),
            "--mbpp-answers", str(answers / "mbpp_plus.jsonl"),
            "--out-dir", str(subset),
        ],
        cwd=evaluator,
        env=env,
    )
    return answers


def evaluate_evalplus(bundle, answers: Path, bench: str, parallel: int, env) -> None:
    evaluator = bundle / "code_multibench_eval"
    run(
        [
            str(evaluator / "runtime/py310/bin/python"),
            "-m", "evalplus.evaluate", EVALPLUS[bench][1],
            f"--samples={answers / (EVALPLUS[bench][0] + '.jsonl')}",
            f"--parallel={parallel}",
            "--test_details=False",
            "--i_just_wanna_run=True",
        ],
        cwd=evaluator,
        env=env,
    )


def evalplus_verdicts(results: dict) -> dict[str, tuple[bool, bool]]:
    """task -> (passed base, passed base and plus)."""
    out: dict[str, tuple[bool, bool]] = {}
    for task, entries in results["eval"].items():
        base = all(entry.get("base_status") == "pass" for entry in entries)
        plus = base and all(entry.get("plus_status") == "pass" for entry in entries)
        out[task] = (base, plus)
    return out


def compare_evalplus(regenerated: dict, archived: dict) -> tuple[list[str], list[str]]:
    new, old = evalplus_verdicts(regenerated), evalplus_verdicts(archived)
    problems: list[str] = []
    labels: list[str] = []
    if set(new) != set(old):
        problems.append("task set differs")
    for task in sorted(set(new) & set(old)):
        if new[task] != old[task]:
            problems.append(f"{task}: replayed {new[task]} != archived {old[task]}")
        for entry_new, entry_old in zip(regenerated["eval"][task], archived["eval"][task]):
            if entry_new.get("plus_status") != entry_old.get("plus_status"):
                labels.append(
                    f"{task}: plus_status {entry_new.get('plus_status')} "
                    f"vs {entry_old.get('plus_status')}"
                )
    return problems, labels


# ---------------------------------------------------------------- cruxeval


def prepare_cruxeval(bundle: Path, run_dir: Path, work: Path, env: dict[str, str]) -> tuple[Path, Path]:
    inputs = bundle / "code_multibench_inputs"
    evaluator = bundle / "code_multibench_eval"
    answers = work / "answers"
    subset = work / "subset"
    answers.mkdir(parents=True, exist_ok=True)
    subset.mkdir(parents=True, exist_ok=True)
    for name in ("cruxeval_i.jsonl", "cruxeval_o.jsonl"):
        shutil.copy2(run_dir / "answers" / name, answers / name)
    run(
        [
            str(evaluator / "runtime/py310/bin/python"),
            "posttrain_aligned/prepare_cruxeval_subset.py",
            "--data", str(inputs / "CRUXEval/cruxeval.jsonl"),
            "--answers-input", str(answers / "cruxeval_i.jsonl"),
            "--answers-output", str(answers / "cruxeval_o.jsonl"),
            "--out-dir", str(subset),
        ],
        cwd=evaluator,
        env=env,
    )
    return subset, answers


def evaluate_cruxeval(bundle, subset: Path, evals: Path, parallel: int, env) -> None:
    evaluator = bundle / "code_multibench_eval"
    evals.mkdir(parents=True, exist_ok=True)
    for mode, name in CRUXEVAL_MODES:
        run(
            [
                str(evaluator / "runtime/py310/bin/python"),
                "vendor/cruxeval/scripts/evaluate_cruxeval.py",
                "--answers", str(subset / f"{name}.jsonl"),
                "--data", str(subset / "cruxeval.jsonl"),
                "--output", str(evals / f"{name}.eval.json"),
                "--mode", mode,
                "--official-repo", str(evaluator / "vendor/cruxeval/official_cruxeval"),
                "--workers", str(parallel),
            ],
            cwd=evaluator,
            env=env,
        )


def cruxeval_verdicts(results: dict) -> dict[str, bool]:
    return {
        sample: any(flags)
        for sample, flags in (results.get("raw_scored_generations") or {}).items()
    }


def compare_cruxeval(regenerated: dict, archived: dict, name: str) -> tuple[list[str], int, int]:
    new, old = cruxeval_verdicts(regenerated), cruxeval_verdicts(archived)
    problems = [
        f"{name}/{sample}: replayed {new[sample]} != archived {old[sample]}"
        for sample in sorted(set(new) & set(old))
        if new[sample] != old[sample]
    ]
    if set(new) != set(old):
        problems.append(f"{name}: sample set differs")
    return problems, sum(new.values()), sum(old.values())


# --------------------------------------------------------------- codebench


def prepare_codebench(bundle: Path, run_dir: Path, work: Path, env: dict[str, str]) -> Path:
    inputs = bundle / "code_multibench_inputs"
    evaluator = bundle / "code_multibench_eval"
    answers = work / "answers"
    subset = work / "subset"
    answers.mkdir(parents=True, exist_ok=True)
    subset.mkdir(parents=True, exist_ok=True)
    for name in (
        "bigcodebench_complete.jsonl",
        "bigcodebench_instruct.jsonl",
        "livecodebench_release_latest.jsonl",
    ):
        shutil.copy2(run_dir / "answers" / name, answers / name)
    run(
        [
            str(evaluator / "runtime/py310/bin/python"),
            "posttrain_aligned/prepare_codebench_subsets.py",
            "--bigcodebench-data", str(inputs / "BigCodeBench/bigcodebench-v0.1.4.jsonl"),
            "--bigcodebench-complete-answers", str(answers / "bigcodebench_complete.jsonl"),
            "--bigcodebench-instruct-answers", str(answers / "bigcodebench_instruct.jsonl"),
            "--livecodebench-data-dir", str(inputs / "LiveCodeBench/code_generation_lite"),
            "--livecodebench-answers", str(answers / "livecodebench_release_latest.jsonl"),
            "--out-dir", str(subset),
        ],
        cwd=evaluator,
        env=env,
    )
    return subset


def evaluate_bigcodebench(bundle, subset: Path, answers: Path, evals: Path, name: str, parallel: int, env) -> None:
    evaluator = bundle / "code_multibench_eval"
    evals.mkdir(parents=True, exist_ok=True)
    run_until_output(
        [
            str(evaluator / "runtime/py310/bin/python"),
            "vendor/bigcodebench/scripts/evaluate_bigcodebench_local.py",
            "--answers", str(answers / f"{name}.jsonl"),
            "--data", str(subset / f"{name}.jsonl"),
            "--official-repo", str(evaluator / "vendor/bigcodebench/official_bigcodebench"),
            "--output", str(evals / f"{name}.eval.json"),
            "--workers", str(parallel),
            "--timeout", "10",
        ],
        cwd=evaluator,
        env=env,
        output=evals / f"{name}.eval.json",
    )


def evaluate_livecodebench(bundle, subset: Path, answers: Path, evals: Path, parallel: int, env) -> None:
    evaluator = bundle / "code_multibench_eval"
    evals.mkdir(parents=True, exist_ok=True)
    run_until_output(
        [
            str(evaluator / "runtime/py310/bin/python"),
            "vendor/livecodebench/scripts/evaluate_livecodebench_local.py",
            "--answers", str(answers / "livecodebench_release_latest.jsonl"),
            "--data-dir", str(subset / "livecodebench"),
            "--official-repo", str(evaluator / "vendor/livecodebench/official_livecodebench"),
            "--release-version", "release_latest",
            "--output", str(evals / "livecodebench_release_latest.eval.json"),
            "--workers", str(parallel),
        ],
        cwd=evaluator,
        env=env,
        output=evals / "livecodebench_release_latest.eval.json",
    )


def codebench_verdicts(payload: dict) -> dict[str, bool]:
    """Per-task pass flags, whichever shape the benchmark saves."""
    if "results" in payload and isinstance(payload["results"], list):
        return {
            str(item.get("task_id")): bool(item.get("passed"))
            for item in payload["results"]
        }
    if "graded" in payload and isinstance(payload["graded"], dict):
        return {str(task): bool(flag) for task, flag in payload["graded"].items()}
    return {}


def compare_codebench(regenerated: dict, archived: dict, name: str) -> tuple[list[str], int, int]:
    new, old = codebench_verdicts(regenerated), codebench_verdicts(archived)
    problems = [
        f"{name}/{task}: replayed {new[task]} != archived {old[task]}"
        for task in sorted(set(new) & set(old))
        if new[task] != old[task]
    ]
    if set(new) != set(old):
        problems.append(f"{name}: task set differs")
    return problems, sum(new.values()), sum(old.values())



# ---------------------------------------------------------------- driver


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument(
        "--bench",
        choices=("humaneval", "mbpp", "cruxeval", "codebench", "both", "all"),
        default="humaneval",
    )
    parser.add_argument(
        "--components",
        default="bigcodebench_complete,bigcodebench_instruct,livecodebench_release_latest",
        help="which codebench components to run",
    )
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    run_dir, bundle = args.run.resolve(), args.bundle.resolve()
    report: dict = {"run": str(run_dir), "benches": {}}
    problems_total: list[str] = []
    work_root = Path(tempfile.mkdtemp(prefix="code-exec-replay-"))

    try:
        if args.bench in ("humaneval", "mbpp", "both"):
            summary_path = run_dir / "evals/evalplus_summary.json"
            if not summary_path.is_file():
                raise SystemExit(f"missing archived evalplus summary: {summary_path}")
            archived_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            benches = ("humaneval", "mbpp") if args.bench == "both" else (args.bench,)
            for bench in benches:
                key = EVALPLUS[bench][0]
                work = work_root / bench
                work.mkdir(parents=True, exist_ok=True)
                env = base_env(bundle, work / "home")
                (work / "home").mkdir(parents=True, exist_ok=True)
                env["HUMANEVAL_OVERRIDE_PATH"] = str(work / "scorer_inputs/evalplus/HumanEvalPlus.jsonl")
                env["MBPP_OVERRIDE_PATH"] = str(work / "scorer_inputs/evalplus/MBPPPlus.jsonl")
                answers = prepare_evalplus(bundle, run_dir, work, env)
                evaluate_evalplus(bundle, answers, bench, args.parallel, env)
                regenerated = json.loads((answers / f"{key}_eval_results.json").read_text())
                archived = json.loads((run_dir / "answers" / f"{key}_eval_results.json").read_text())
                problems, labels = compare_evalplus(regenerated, archived)
                problems_total.extend(problems)
                new, old = evalplus_verdicts(regenerated), evalplus_verdicts(archived)
                detail = {
                    "tasks": len(new),
                    "base_replayed": sum(1 for base, _ in new.values() if base),
                    "base_archived": sum(1 for base, _ in old.values() if base),
                    "plus_replayed": sum(1 for _, plus in new.values() if plus),
                    "plus_archived": sum(1 for _, plus in old.values() if plus),
                    "summary_plus_correct": (archived_summary.get(key) or {}).get("plus_correct"),
                    "problems": problems,
                    "status_label_changes": labels,
                }
                if detail["plus_replayed"] != detail["plus_archived"]:
                    problems_total.append(f"{key}: plus counts differ")
                if detail["summary_plus_correct"] not in (None, detail["plus_archived"]):
                    problems_total.append(f"{key}: archive summary disagrees with its own verdicts")
                report["benches"][key] = detail

        if args.bench == "cruxeval":
            work = work_root / "cruxeval"
            work.mkdir(parents=True, exist_ok=True)
            env = base_env(bundle, work / "home")
            (work / "home").mkdir(parents=True, exist_ok=True)
            subset, _ = prepare_cruxeval(bundle, run_dir, work, env)
            evaluate_cruxeval(bundle, subset, work / "evals", args.parallel, env)
            detail = {"problems": [], "modes": {}}
            for _, name in CRUXEVAL_MODES:
                regenerated = json.loads((work / "evals" / f"{name}.eval.json").read_text())
                archived = json.loads((run_dir / "evals" / f"{name}.eval.json").read_text())
                problems, new_pass, old_pass = compare_cruxeval(regenerated, archived, name)
                detail["problems"].extend(problems)
                detail["modes"][name] = {"passed_replayed": new_pass, "passed_archived": old_pass}
                if new_pass != old_pass:
                    problems_total.append(f"{name}: pass counts {new_pass} != {old_pass}")
            problems_total.extend(detail["problems"])
            report["benches"]["cruxeval"] = detail
        if args.bench in ("codebench", "all"):
            work = work_root / "codebench"
            work.mkdir(parents=True, exist_ok=True)
            env = base_env(bundle, work / "home")
            (work / "home").mkdir(parents=True, exist_ok=True)
            subset = prepare_codebench(bundle, run_dir, work, env)
            answers = work / "answers"
            evals = work / "evals"
            wanted = [c.strip() for c in args.components.split(",") if c.strip()]
            detail = {"problems": [], "components": {}}
            if "bigcodebench_complete" in wanted or "bigcodebench_instruct" in wanted:
                for name in ("bigcodebench_complete", "bigcodebench_instruct"):
                    if name not in wanted:
                        continue
                    evaluate_bigcodebench(bundle, subset, answers, evals, name, args.parallel, env)
            if "livecodebench_release_latest" in wanted:
                evaluate_livecodebench(bundle, subset, answers, evals, args.parallel, env)
            for name in wanted:
                regenerated = json.loads((evals / f"{name}.eval.json").read_text())
                archived = json.loads((run_dir / "evals" / f"{name}.eval.json").read_text())
                problems, new_pass, old_pass = compare_codebench(regenerated, archived, name)
                detail["problems"].extend(problems)
                detail["components"][name] = {
                    "passed_replayed": new_pass,
                    "passed_archived": old_pass,
                    "differences": len(problems),
                    "first_differences": problems[:5],
                }
                if new_pass != old_pass:
                    problems_total.append(f"{name}: pass counts {new_pass} != {old_pass}")
            problems_total.extend(detail["problems"])
            report["benches"]["codebench"] = detail

    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    report["problems"] = problems_total
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for key, detail in report["benches"].items():
            print(f"{key}:")
            if "components" in detail:
                for name, counts in detail["components"].items():
                    print(f"  {name}: replayed {counts['passed_replayed']} / archived "
                          f"{counts['passed_archived']} ({counts['differences']} differences)")
            elif "modes" in detail:
                for name, counts in detail["modes"].items():
                    print(f"  {name}: replayed {counts['passed_replayed']} / archived {counts['passed_archived']}")
            else:
                print(f"  tasks {detail['tasks']}: base {detail['base_replayed']}/{detail['base_archived']}, "
                      f"plus {detail['plus_replayed']}/{detail['plus_archived']}")
                if detail["status_label_changes"]:
                    print(f"  label-only changes: {len(detail['status_label_changes'])}")
            print(f"  problems: {len(detail['problems'])}")
        print(f"total problems: {len(problems_total)}")
    return 0 if not problems_total else 1


if __name__ == "__main__":
    sys.exit(main())
