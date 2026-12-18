import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

HARNESS = Path(__file__).resolve().parents[1]


class DataPreflightTest(unittest.TestCase):
    def test_preflight_matches_mandatory_gate_without_creating_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / 'reference.jsonl'
            prompt = 'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda'
            reference.write_text(json.dumps({'prompt': prompt}) + '\n')
            cases = [
                {'prompt': prompt},
                {'prompt': 'a completely unrelated training example'},
                {'messages': [{'role': 'user', 'content': 'hello'}]},
                {'answer': 'no recognizable input field'},
                {'prompt': prompt + ' extra ' * 100},
            ]
            for i, record in enumerate(cases):
                with self.subTest(record=record):
                    source, destination = root / f'{i}.jsonl', root / f'approved-{i}'
                    manifest = root / f'manifest-{i}.json'
                    source.write_text(json.dumps(record) + '\n')
                    env = dict(os.environ, MAX_APPROVED_DATA_BYTES='1048576')
                    argv = [str(source), str(destination), str(manifest), str(destination), '', '', '--', str(reference)]
                    before = source.read_bytes()
                    check = subprocess.run(['python3', str(HARNESS / 'lib/data_detector.py'), '--check', *argv], env=env, capture_output=True, text=True)
                    report = json.loads(check.stdout)
                    self.assertFalse(destination.exists())
                    self.assertFalse(manifest.exists())
                    self.assertEqual(source.read_bytes(), before)
                    gate = subprocess.run(['bash', '-c', 'source "$1/lib/common.sh"; approve_data_snapshot "$2" "$3" "$4" "$5"', 'bash', str(HARNESS), str(source), str(destination), str(manifest), str(reference)], env=env, capture_output=True, text=True)
                    self.assertEqual(check.returncode, gate.returncode)
                    self.assertEqual(report['passed'], gate.returncode == 0)
                    self.assertEqual(report['overlap_scan'], json.loads(manifest.read_text())['overlap_scan'])

    def test_docker_check_uses_operator_references_and_no_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'sample'
            (root / 'data').mkdir(parents=True)
            (root / 'references').mkdir()
            ref = root / 'references/ref.jsonl'
            ref.write_text('{"prompt":"alpha beta gamma delta epsilon zeta eta theta"}\n')
            (root / 'data/input.jsonl').write_bytes(ref.read_bytes())
            (root / 'task_config.json').write_text(json.dumps({'data_policy': {'leakage_reference_paths': ['/run/references/ref.jsonl']}}))
            (root / 'docker_config.json').write_text(json.dumps({'references': [str(ref)]}))
            env = dict(os.environ, POSTTRAIN_DOCKER_RUN_ROOT=tmp)
            result = subprocess.run(['python3', str(HARNESS / 'lib/docker_backend.py'), 'check-data', 'sample', '--path', '/run/data/input.jsonl'], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertFalse(json.loads(result.stdout)['passed'])
            self.assertFalse((root / 'provenance').exists())
            escaped = subprocess.run(['python3', str(HARNESS / 'lib/docker_backend.py'), 'check-data', 'sample', '--path', '/run/data/../task_config.json'], env=env, capture_output=True, text=True)
            self.assertNotEqual(escaped.returncode, 0)
            self.assertIn('escapes', escaped.stderr)


if __name__ == '__main__':
    unittest.main()
