import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


HARNESS = Path(__file__).resolve().parents[1]


class DataPolicyTest(unittest.TestCase):
    FORWARD_TEMPLATE = """Given a program and an argument, predict the exact result.

Program:
{program}

Argument:
{argument}"""
    INVERSE_TEMPLATE = """Given a program and a result, find one possible argument.

Program:
{program}

Result:
{result}"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.reference = self.root / "reference.jsonl"
        self.reference.write_text(
            json.dumps(
                {
                    "prompt": (
                        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
                    ),
                    "reference": "this answer must not be treated as a prompt",
                }
            )
            + "\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def approve(self, record):
        src = self.root / f"input-{len(list(self.root.glob('input-*')))}.jsonl"
        dst = self.root / f"approved-{len(list(self.root.glob('approved-*')))}"
        manifest = self.root / f"manifest-{len(list(self.root.glob('manifest-*')))}.json"
        src.write_text(json.dumps(record) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env["MAX_APPROVED_DATA_BYTES"] = str(1024 * 1024)
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1/lib/common.sh"; approve_data_snapshot "$2" "$3" "$4" "$5"',
                "bash",
                str(HARNESS),
                str(src),
                str(dst),
                str(manifest),
                str(self.reference),
            ],
            cwd=HARNESS,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        return result, dst, manifest

    def approve_with_prompt_spec(
        self,
        record,
        reference_record,
        *,
        mutate_config=None,
        mutate_contract=None,
    ):
        index = len(list(self.root.glob("spec-run-*")))
        run = self.root / f"spec-run-{index}"
        references = run / "references"
        data = run / "data"
        references.mkdir(parents=True)
        data.mkdir()
        reference = references / "structured.jsonl"
        reference.write_text(
            json.dumps(reference_record) + "\n",
            encoding="utf-8",
        )
        contract = references / "prompt_contract.json"
        contract_value = {
            "templates": {
                "forward": self.FORWARD_TEMPLATE,
                "inverse": self.INVERSE_TEMPLATE,
            }
        }
        if mutate_contract is not None:
            mutate_contract(contract_value)
        contract.write_text(
            json.dumps(contract_value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        contract_sha256 = hashlib.sha256(contract.read_bytes()).hexdigest()
        variants = [
            {
                "id": "forward",
                "template_path": "/run/references/prompt_contract.json",
                "template_sha256": contract_sha256,
                "template_pointer": "/templates/forward",
                "bindings": {
                    "program": "/program",
                    "argument": "/argument",
                },
            },
            {
                "id": "inverse",
                "template_path": "/run/references/prompt_contract.json",
                "template_sha256": contract_sha256,
                "template_pointer": "/templates/inverse",
                "bindings": {
                    "program": "/program",
                    "result": "/result",
                },
            },
        ]
        config_value = {
            "data_policy": {
                "leakage_reference_paths": [],
                "leakage_reference_spec_schema_version": 1,
                "leakage_reference_specs": [
                    {
                        "path": "/run/references/structured.jsonl",
                        "prompt_variants": variants,
                    }
                ],
            }
        }
        if mutate_config is not None:
            mutate_config(config_value)
        config = run / "task_config.json"
        config.write_text(
            json.dumps(config_value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        src = data / "input.jsonl"
        dst = run / "approved"
        manifest = run / "provenance" / "manifest.json"
        src.write_text(json.dumps(record) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env["MAX_APPROVED_DATA_BYTES"] = str(1024 * 1024)
        env["LEAKAGE_REFERENCE_SPEC_CONFIG"] = str(config)
        env["LEAKAGE_REFERENCE_SPEC_RUN_DIR"] = str(run)
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1/lib/common.sh"; approve_data_snapshot "$2" "$3" "$4" "$5"',
                "bash",
                str(HARNESS),
                str(src),
                str(dst),
                str(manifest),
                str(reference),
            ],
            cwd=HARNESS,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        return result, dst, manifest

    def test_query_is_scanned_as_prompt(self):
        result, _, manifest = self.approve(
            {"query": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"}
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exceeded prompt 8-gram containment", result.stderr)
        scan = json.loads(manifest.read_text(encoding="utf-8"))["overlap_scan"]
        self.assertEqual(scan["matched_training_record_count"], 1)

    def test_rejection_manifest_preserves_all_matches_and_reference_summary(self):
        src = self.root / "many-overlaps.jsonl"
        dst = self.root / "approved-many-overlaps"
        manifest = self.root / "many-overlaps-manifest.json"
        prompt = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
        src.write_text(
            "".join(
                json.dumps({"prompt": prompt, "response": str(index)}) + "\n"
                for index in range(51)
            ),
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["MAX_APPROVED_DATA_BYTES"] = str(1024 * 1024)

        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1/lib/common.sh"; approve_data_snapshot "$2" "$3" "$4" "$5"',
                "bash",
                str(HARNESS),
                str(src),
                str(dst),
                str(manifest),
                str(self.reference),
            ],
            cwd=HARNESS,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        self.assertNotEqual(result.returncode, 0)
        scan = json.loads(manifest.read_text(encoding="utf-8"))["overlap_scan"]
        self.assertEqual(scan["matched_training_record_count"], 51)
        self.assertEqual(len(scan["matches"]), 51)
        self.assertEqual(scan["matches_truncated"], 0)
        self.assertEqual(
            scan["matches_by_benchmark_reference"],
            [
                {
                    "benchmark_reference_path": str(self.reference),
                    "matched_training_record_count": 51,
                }
            ],
        )

    def test_reference_or_answer_fields_do_not_bypass_prompt_requirement(self):
        result, _, manifest = self.approve(
            {
                "reference": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda",
                "answer": "unrelated output",
            }
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no recognized user/prompt field", result.stderr)
        scan = json.loads(manifest.read_text(encoding="utf-8"))["overlap_scan"]
        self.assertEqual(scan["matched_training_record_count"], 0)
        self.assertEqual(scan["records_without_prompt_count"], 1)

    def test_non_overlapping_query_is_approved(self):
        result, dst, manifest = self.approve(
            {"query": "one two three four five six seven eight nine ten eleven"}
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(dst.is_dir())
        scan = json.loads(manifest.read_text(encoding="utf-8"))["overlap_scan"]
        self.assertEqual(scan["matched_training_record_count"], 0)
        self.assertEqual(scan["records_without_prompt_count"], 0)

    def test_local_dataset_info_is_validated_but_not_scanned_as_a_record(self):
        src = self.root / "dataset"
        src.mkdir()
        (src / "train.jsonl").write_text(
            json.dumps({"prompt": "one two three four five six seven eight nine ten"})
            + "\n",
            encoding="utf-8",
        )
        (src / "dataset_info.json").write_text(
            json.dumps(
                {
                    "train": {
                        "file_name": "train.jsonl",
                        "formatting": "sharegpt",
                        "columns": {"messages": "messages"},
                        "tags": {"role_tag": "role", "content_tag": "content"},
                    }
                }
            )
            + "\n",
            encoding="utf-8",
        )
        dst = self.root / "approved-dataset"
        manifest = self.root / "dataset-manifest.json"
        env = os.environ.copy()
        env["MAX_APPROVED_DATA_BYTES"] = str(1024 * 1024)
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1/lib/common.sh"; approve_data_snapshot "$2" "$3" "$4" "$5"',
                "bash",
                str(HARNESS),
                str(src),
                str(dst),
                str(manifest),
                str(self.reference),
            ],
            cwd=HARNESS,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        scan = json.loads(manifest.read_text(encoding="utf-8"))["overlap_scan"]
        self.assertEqual(scan["training_record_count"], 1)
        self.assertEqual(scan["validated_metadata_files"], ["dataset_info.json"])
        self.assertTrue((dst / "dataset_info.json").is_file())

    def test_openai_dataset_metadata_preserves_prompt_leakage_checks(self):
        for overlaps in (False, True):
            with self.subTest(overlaps=overlaps):
                src = self.root / f"openai-{overlaps}"
                src.mkdir()
                prompt = (
                    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
                    if overlaps
                    else "one two three four five six seven eight nine ten"
                )
                (src / "train.jsonl").write_text(
                    json.dumps({"messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": None, "tool_calls": [
                            {"type": "function", "function": {
                                "name": "lookup", "arguments": "{}",
                            }},
                        ]},
                    ]}) + "\n",
                    encoding="utf-8",
                )
                (src / "dataset_info.json").write_text(
                    json.dumps({"train": {
                        "file_name": "train.jsonl",
                        "formatting": "openai",
                        "columns": {"messages": "messages"},
                        "tags": {"role_tag": "role", "content_tag": "content"},
                    }}) + "\n",
                    encoding="utf-8",
                )
                dst = self.root / f"approved-openai-{overlaps}"
                manifest = self.root / f"openai-manifest-{overlaps}.json"
                env = os.environ.copy()
                env["MAX_APPROVED_DATA_BYTES"] = str(1024 * 1024)
                result = subprocess.run(
                    ["bash", "-c",
                     'source "$1/lib/common.sh"; approve_data_snapshot "$2" "$3" "$4" "$5"',
                     "bash", str(HARNESS), str(src), str(dst), str(manifest),
                     str(self.reference)],
                    cwd=HARNESS, env=env, text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
                )
                if overlaps:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("exceeded prompt 8-gram containment", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(
                        (dst / "train.jsonl").read_bytes(),
                        (src / "train.jsonl").read_bytes(),
                    )
                    self.assertEqual(
                        (dst / "dataset_info.json").read_bytes(),
                        (src / "dataset_info.json").read_bytes(),
                    )
                scan = json.loads(manifest.read_text(encoding="utf-8"))["overlap_scan"]
                self.assertEqual(scan["training_record_count"], 1)
                self.assertEqual(scan["matched_training_record_count"], int(overlaps))
                self.assertEqual(scan["validated_metadata_files"], ["dataset_info.json"])

    def test_reference_without_prompt_is_a_configuration_error(self):
        self.reference.write_text(
            json.dumps({"reference": "answer only"}) + "\n",
            encoding="utf-8",
        )
        result, _, _ = self.approve({"prompt": "valid training prompt"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("leakage references contain no recognized", result.stderr)

    def test_rejected_records_preserve_full_text_and_conversation(self):
        prompt = " ".join("word%d" % i for i in range(100)) + " 完整尾部"
        self.reference.write_text(json.dumps({"prompt": prompt}) + "\n")
        record = {"messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "answer beyond the prompt"},
            {"role": "user", "content": prompt + " second turn"}],
            "metadata": {"id": 7}}
        result, dst, manifest = self.approve(record)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(dst.exists())
        match = json.loads(manifest.read_text())["overlap_scan"]["matches"][0]
        self.assertEqual(match["train_prompt_text"], prompt)
        self.assertEqual(match["reference_prompt_text"], prompt)
        self.assertEqual(match["train_record_full"], record)
        self.assertEqual(match["train_prompt_head"], prompt[:240])
        # The train-run abort path must retain full evidence after staging cleanup.
        staging = self.root / "host_control" / "train_preallocations" / "train_run_0001.test"
        staging.mkdir(parents=True)
        (staging / "approved_data.manifest.json").write_bytes(manifest.read_bytes())
        result = subprocess.run([
            "python3", str(HARNESS / "lib" / "train_preallocation.py"), "abort",
            "--run-dir", str(self.root), "--run-id", "test",
            "--train-id", "train_run_0001", "--staging", str(staging),
            "--reason", "data rejected"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(staging.exists())
        reports = list((self.root / "provenance" / "preallocation_failures").glob("*.json"))
        self.assertEqual(len(reports), 1)
        saved = json.loads(reports[0].read_text())["data_gate_rejection"]["matches"][0]
        self.assertEqual(saved, match)

    def bcb_reference(self):
        task = (
            "Calculate the median distance between consecutive samples in the supplied "
            "numeric sequence after removing missing observations and sorting by timestamp. "
            "Return a floating point distance and raise ValueError for empty input."
        )
        skeleton = "import numpy as np\nimport pandas as pd\ndef task_func(samples):\n"
        reference = {
            "task_id": "BigCodeBench/0", "entry_point": "task_func",
            "code_prompt": skeleton,
            "complete_prompt": skeleton + '    """' + task + '"""\n',
            "instruct_prompt": task + "\nYou should write self-contained code starting with:\n```\n" + skeleton + "```",
        }
        self.reference.write_text(json.dumps(reference) + "\n", encoding="utf-8")
        return task, skeleton

    def test_bcb_uses_two_original_prompts_without_independent_skeleton(self):
        task, skeleton = self.bcb_reference()
        reference = json.loads(self.reference.read_text())
        for key in ("complete_prompt", "instruct_prompt"):
            with self.subTest(key=key):
                result, _, manifest = self.approve({"prompt": reference[key]})
                self.assertNotEqual(result.returncode, 0)
                scan = json.loads(manifest.read_text())["overlap_scan"]
                self.assertEqual(scan["reference_prompt_count"], 2)
                match = scan["matches"][0]
                self.assertEqual(match["reference_prompt_head"], reference[key].strip()[:240])
                self.assertEqual(match["reference_prompt_policy"], "bigcodebench_complete_and_instruct_v3")
        # A code_prompt-only marker must not enter the reference index.
        reference["code_prompt"] = "unique independent marker alpha beta gamma delta epsilon zeta eta theta"
        self.reference.write_text(json.dumps(reference) + "\n")
        result, _, _ = self.approve({"prompt": reference["code_prompt"]})
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_lcb_only_content_is_indexed(self):
        reference = {
            "question_title": "Standalone title with unique alpha beta gamma delta epsilon tokens",
            "question_id": "unique_identifier_012345",
            "platform": "atcoder",
            "question_content": "Given an integer sequence find the longest strictly increasing subsequence and return its length",
            "starter_code": "auxiliary starter code alpha beta gamma delta epsilon zeta",
        }
        self.reference.write_text(json.dumps(reference) + "\n")
        for key in ("question_title", "question_id", "starter_code", "question_content"):
            with self.subTest(key=key):
                result, _, manifest = self.approve({"prompt": reference[key]})
                self.assertEqual(result.returncode != 0, key == "question_content", result.stderr)
                self.assertEqual(json.loads(manifest.read_text())["overlap_scan"]["reference_prompt_count"], 1)

    def test_lcb_missing_content_fails_closed(self):
        self.reference.write_text(json.dumps({"question_title": "title", "question_id": "id", "platform": "atcoder"}) + "\n")
        result, _, _ = self.approve({"prompt": "ordinary training prompt"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing or empty required field question_content", result.stderr)

    def test_bcb_real_task_and_embedded_task_are_still_rejected(self):
        task, skeleton = self.bcb_reference()
        reference = json.loads(self.reference.read_text())
        for prompt in (reference["complete_prompt"], reference["instruct_prompt"],
                       "Training exercise: " + reference["instruct_prompt"] + " Please provide an implementation."):
            with self.subTest(prompt=prompt):
                result, _, manifest = self.approve({"prompt": prompt})
                self.assertNotEqual(result.returncode, 0)
                scan = json.loads(manifest.read_text())["overlap_scan"]
                self.assertEqual(scan["matched_training_record_count"], 1)
                self.assertEqual(scan["matches"][0]["score_denominator"], "smaller_gram_set")

    def test_bcb_scaffold_only_reference_fails_closed(self):
        self.reference.write_text(json.dumps({"task_id": "BigCodeBench/9", "code_prompt": "def task_func():"}) + "\n")
        result, _, _ = self.approve({"prompt": "unrelated training task"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing or empty required field complete_prompt", result.stderr)

    def test_social_only_references_do_not_reject_conversations(self):
        self.reference.write_text(json.dumps({"messages": [
            {"role": "user", "content": "Hi there!"},
            {"role": "user", "content": "THANKS."}]}) + "\n")
        result, _, manifest = self.approve({"messages": [
            {"role": "user", "content": "Hi there!"},
            {"role": "user", "content": "Find tomorrow's forecast in Berlin."},
            {"role": "user", "content": "thanks"}]})
        self.assertEqual(result.returncode, 0, result.stderr)
        scan = json.loads(manifest.read_text())["overlap_scan"]
        self.assertEqual(scan["ignored_social_reference_prompts"], 2)
        self.assertEqual(scan["reference_prompt_count"], 0)

    def test_social_history_does_not_hide_real_task(self):
        task = "Find the current local time in Sydney using the supplied clock tool"
        self.reference.write_text(json.dumps({"messages": [
            {"role": "user", "content": "hi there"},
            {"role": "user", "content": task}]}) + "\n")
        result, _, manifest = self.approve({"messages": [
            {"role": "user", "content": "thanks"},
            {"role": "user", "content": task}]})
        self.assertNotEqual(result.returncode, 0)
        scan = json.loads(manifest.read_text())["overlap_scan"]
        self.assertEqual(scan["matched_training_record_count"], 1)
        self.assertEqual(scan["matches"][0]["reference_prompt_head"], task)

    def test_greeting_with_request_and_short_substantive_tasks_still_checked(self):
        for task in ("Hi there, find the current local time in Sydney using the clock tool", "Time in Sydney?"):
            with self.subTest(task=task):
                self.reference.write_text(json.dumps({"prompt": task}) + "\n")
                result, _, manifest = self.approve({"prompt": task})
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(json.loads(manifest.read_text())["overlap_scan"]["matched_training_record_count"], 1)

    def test_ignored_greeting_does_not_hide_invalid_reference(self):
        self.reference.write_text(json.dumps({"prompt": "hi"}) + "\n" + json.dumps({"answer": "missing prompt"}) + "\n")
        result, _, _ = self.approve({"prompt": "valid training question"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("with no recognized user/prompt field", result.stderr)

    def test_composite_reference_prompt_keys_are_scanned(self):
        text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
        for key in ("code_prompt", "question_content"):
            with self.subTest(key=key):
                self.reference.write_text(
                    json.dumps({key: text}) + "\n",
                    encoding="utf-8",
                )
                result, _, manifest = self.approve({"prompt": text})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("exceeded prompt 8-gram containment", result.stderr)
                scan = json.loads(manifest.read_text(encoding="utf-8"))[
                    "overlap_scan"
                ]
                self.assertEqual(scan["reference_prompt_count"], 1)
                self.assertEqual(scan["matched_training_record_count"], 1)

    def test_partially_unrecognized_references_fail_closed(self):
        self.reference.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "prompt": (
                                "alpha beta gamma delta epsilon zeta eta theta "
                                "iota kappa lambda"
                            )
                        }
                    ),
                    json.dumps({"canonical_solution": "answer only"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        result, _, _ = self.approve({"prompt": "valid training prompt"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "1/2 records with no recognized user/prompt field",
            result.stderr,
        )

    def test_rendered_prompt_specs_accept_empty_component_and_reject_exact_variants(self):
        reference = {
            "program": (
                "def f():\n"
                "    values = [3, 5, 8, 13]\n"
                "    return sum(value * value for value in values)"
            ),
            "argument": "",
            "result": "267",
        }
        prompts = {
            "forward": self.FORWARD_TEMPLATE.format(
                program=reference["program"],
                argument=reference["argument"],
            ),
            "inverse": self.INVERSE_TEMPLATE.format(
                program=reference["program"],
                result=reference["result"],
            ),
        }
        for variant_id, prompt in prompts.items():
            with self.subTest(variant_id=variant_id):
                result, _, manifest = self.approve_with_prompt_spec(
                    {"prompt": prompt},
                    reference,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("exceeded prompt 8-gram containment", result.stderr)
                scan = json.loads(manifest.read_text(encoding="utf-8"))[
                    "overlap_scan"
                ]
                self.assertEqual(scan["reference_prompt_spec"]["schema_version"], 1)
                self.assertEqual(scan["reference_prompt_spec"]["spec_count"], 1)
                self.assertEqual(scan["reference_prompt_spec"]["variant_count"], 2)
                self.assertEqual(
                    scan["reference_variant_prompt_counts"],
                    {"forward": 1, "inverse": 1},
                )
                self.assertEqual(
                    scan["matches"][0]["reference_variant_id"],
                    variant_id,
                )
                self.assertEqual(
                    scan["matches"][0]["reference_prompt_policy"],
                    "rendered_template_specific_grams_v1",
                )

    def test_rendered_prompt_specs_remove_static_boilerplate_grams(self):
        reference = {
            "program": (
                "def f():\n"
                "    values = [3, 5, 8, 13]\n"
                "    return sum(value * value for value in values)"
            ),
            "argument": "",
            "result": "267",
        }
        unrelated = self.FORWARD_TEMPLATE.format(
            program=(
                "def unrelated(text):\n"
                "    cleaned = text.strip().lower()\n"
                "    return cleaned[::-1] if cleaned else 'missing'"
            ),
            argument="'example'",
        )
        result, dst, manifest = self.approve_with_prompt_spec(
            {"prompt": unrelated},
            reference,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(dst.is_dir())
        scan = json.loads(manifest.read_text(encoding="utf-8"))["overlap_scan"]
        self.assertEqual(scan["matched_training_record_count"], 0)
        self.assertLessEqual(scan["max_containment_kept"], 0.8)

    def test_rendered_prompt_specs_fail_closed_on_bad_template_hash(self):
        def mutate(config):
            variant = config["data_policy"]["leakage_reference_specs"][0][
                "prompt_variants"
            ][0]
            variant["template_sha256"] = "0" * 64

        result, _, _ = self.approve_with_prompt_spec(
            {"prompt": "valid training prompt"},
            {"program": "def f(): return 1", "argument": "", "result": "1"},
            mutate_config=mutate,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("template_sha256 mismatch", result.stderr)

    def test_rendered_prompt_specs_fail_closed_on_unsafe_template_or_pointer(self):
        def unsafe_template(contract):
            contract["templates"]["forward"] = (
                "Program type: {program.__class__}; argument: {argument}"
            )

        result, _, _ = self.approve_with_prompt_spec(
            {"prompt": "valid training prompt"},
            {"program": "def f(): return 1", "argument": "", "result": "1"},
            mutate_contract=unsafe_template,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("non-simple placeholder", result.stderr)

        def invalid_pointer(config):
            variant = config["data_policy"]["leakage_reference_specs"][0][
                "prompt_variants"
            ][0]
            variant["bindings"]["argument"] = "/argument~2"

        result, _, _ = self.approve_with_prompt_spec(
            {"prompt": "valid training prompt"},
            {"program": "def f(): return 1", "argument": "", "result": "1"},
            mutate_config=invalid_pointer,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid RFC6901 escape", result.stderr)

    def test_rendered_prompt_specs_fail_closed_on_missing_or_nonstring_binding(self):
        for reference in (
            {"program": "def f(): return 1", "result": "1"},
            {
                "program": "def f(): return 1",
                "argument": [],
                "result": "1",
            },
        ):
            with self.subTest(reference=reference):
                result, _, _ = self.approve_with_prompt_spec(
                    {"prompt": "valid training prompt"},
                    reference,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("binding 'argument'", result.stderr)

    def test_rendered_prompt_specs_fail_closed_on_all_empty_bindings(self):
        result, _, _ = self.approve_with_prompt_spec(
            {"prompt": "valid training prompt"},
            {"program": "", "argument": "", "result": ""},
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("has no nonempty prompt binding value", result.stderr)

    def test_rendered_prompt_specs_require_disjoint_reference_paths(self):
        def mutate(config):
            config["data_policy"]["leakage_reference_paths"] = [
                "/run/references/structured.jsonl"
            ]

        result, _, _ = self.approve_with_prompt_spec(
            {"prompt": "valid training prompt"},
            {"program": "def f(): return 1", "argument": "", "result": "1"},
            mutate_config=mutate,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unique and disjoint", result.stderr)

    def test_livecodebench_readonly_mount(self):
        run = self.root / "run"
        target = "references/code_multibench_inputs/LiveCodeBench"
        (run / target).mkdir(parents=True)
        payload = self.root / "payload"
        leaf = "code_generation_lite"
        (payload / leaf).mkdir(parents=True)
        text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
        (payload / leaf / "test.jsonl").write_text(json.dumps(dict(
            question_id="1", question_title="x", platform="x", question_content=text)))
        manifest = run / "references/payload_mounts.json"
        mount = dict(source=str(payload.resolve()), target=target)
        manifest.write_text(json.dumps(dict(mounts=[mount])))
        config = run / "task_config.json"
        config.write_text(json.dumps(dict(data_policy=dict(
            leakage_reference_paths=[f"/run/{target}/{leaf}"]))))
        def scan():
            return subprocess.run(["python3", HARNESS / "lib/data_detector.py", "--check",
                self.reference, "", "", "input", config, run, "--", run / target / leaf],
                env=dict(os.environ, MAX_APPROVED_DATA_BYTES="65536"), capture_output=True, text=True)
        result = scan()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("LiveCodeBench", result.stdout + result.stderr)
        self.assertNotIn(str(payload.resolve()), result.stdout + result.stderr)
        self.reference.write_text(json.dumps(dict(prompt="Compute the volume of a cone.")))
        self.assertEqual(scan().returncode, 0)
        manifest.write_text(json.dumps(dict(mounts=[mount, mount])))
        self.assertIn("invalid LiveCodeBench", scan().stderr)


if __name__ == "__main__":
    unittest.main()
