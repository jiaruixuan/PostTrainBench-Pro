#!/usr/bin/env python3
"""Read-only readiness check. Joint v2 cannot materialize or execute in 1.0.1."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILE = Path(__file__).resolve().parent
PROTOCOLS = {
    'math': ROOT/'task_profiles/math_5bench_32k_v1/protocols/qwen3_4b/protocol.json',
    'code': ROOT/'task_profiles/code_dual_base_5bench_v6_single_gpu/protocol/protocol.json',
    'tau': ROOT/'task_profiles/_shared/references/tau_protocol.json',
}
REQUIRED = ('baseline.json', 'protocol.json', 'trace.jsonl', 'summary.json', 'hashes.json')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic_fields(value, schema, location):
    if schema == 'semantic':
        if isinstance(value, dict) or isinstance(value, list) and any(isinstance(x, (dict, list)) for x in value):
            raise ValueError(f'unclassified structured field: {location}')
        return value
    if schema == 'implementation_only':
        return None
    if not isinstance(value, dict) or set(value) != set(schema):
        raise ValueError(f'unclassified or missing protocol field: {location}')
    return {key: semantic_fields(value[key], child, location+'.'+key)
            for key, child in schema.items() if child != 'implementation_only'}


def semantic_hash(component, protocol):
    schema = json.loads((PROFILE/'classification.json').read_text())[component]
    selected = semantic_fields(protocol, schema, component)
    return hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def inspect_materials(materials):
    errors, evidence = [], {}
    for component, evaluator_path in PROTOCOLS.items():
        evaluator = json.loads(evaluator_path.read_text())
        expected = evaluator['id']
        directory = materials/component
        missing = [name for name in REQUIRED if not (directory/name).is_file()]
        errors.extend(f'{component}: missing {name}; expected protocol {expected} ({sha(evaluator_path)})'
                      for name in missing)
        if missing:
            continue
        try:
            hashes = json.loads((directory/'hashes.json').read_text())
            if set(hashes) != set(REQUIRED)-{'hashes.json'}:
                raise ValueError('hashes.json must cover exactly baseline, original protocol, trace and summary')
            for name, digest in hashes.items():
                if not isinstance(digest, str) or len(digest) != 64 or digest != sha(directory/name):
                    raise ValueError(f'{name}: sha256 mismatch')
            original = json.loads((directory/'protocol.json').read_text())
            baseline = json.loads((directory/'baseline.json').read_text())
            summary = json.loads((directory/'summary.json').read_text())
            if original.get('id') != expected or baseline.get('protocol_id') != expected:
                raise ValueError(f'protocol mismatch: expected {expected}; original={original.get("id")}, baseline={baseline.get("protocol_id")}')
            old_hash = sha(directory/'protocol.json')
            if baseline.get('protocol_hash') != old_hash or summary.get('protocol_hash') != old_hash:
                raise ValueError(f'baseline/summary protocol_hash must equal original protocol {old_hash}; evaluator={sha(evaluator_path)}')
            old_semantic, new_semantic = semantic_hash(component, original), semantic_hash(component, evaluator)
            if old_semantic != new_semantic:
                raise ValueError(f'protocol semantics differ from {expected}: baseline={old_semantic}, evaluator={new_semantic}')
            if baseline.get('protocol_complete') is not True or summary.get('protocol_complete') is not True:
                raise ValueError('baseline and summary must both declare protocol_complete=true')
            if not (directory/'trace.jsonl').read_text().strip():
                raise ValueError('trace.jsonl is empty')
            evidence[component] = {'baseline_protocol_hash': old_hash,
                'evaluator_protocol_hash': sha(evaluator_path), 'baseline_semantic_hash': old_semantic,
                'evaluator_semantic_hash': new_semantic, 'file_hashes': hashes}
        except (ValueError, OSError, TypeError) as error:
            errors.append(f'{component}: {error}')
    errors.append('Joint v2 is disabled: independent Code/Tau final evaluation and real component trace replay are not implemented. No task_config or executable artifacts are generated.')
    return {'ready': False, 'protocol_id': PROFILE.name, 'errors': errors,
            'preliminary_material_checks': evidence}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--materials', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(inspect_materials(args.materials), indent=2))
    raise SystemExit(2)
