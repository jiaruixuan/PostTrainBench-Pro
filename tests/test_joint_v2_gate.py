import importlib.util
import itertools
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('joint_v2_gate',ROOT/'task_profiles/joint_qwen3_4b_math_code_tooluse_v2/check_materials.py')
gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)

class JointV2GateTest(unittest.TestCase):
    def fixture(self,root):
        for component,path in gate.PROTOCOLS.items():
            d=root/component;d.mkdir()
            (d/'protocol.json').write_bytes(path.read_bytes())
            protocol=json.loads(path.read_text())
            value={'protocol_id':protocol['id'],'protocol_hash':gate.sha(path),'protocol_complete':True}
            for name in ('baseline.json','summary.json'):(d/name).write_text(json.dumps(value))
            (d/'trace.jsonl').write_text('{}\n')
            (d/'hashes.json').write_text(json.dumps({name:gate.sha(d/name) for name in gate.REQUIRED if name!='hashes.json'}))

    def test_every_missing_component_combination_is_rejected_without_writes(self):
        for available in itertools.product((False,True),repeat=3):
            with self.subTest(available=available),tempfile.TemporaryDirectory() as t:
                root=Path(t);self.fixture(root)
                for component,keep in zip(gate.PROTOCOLS,available):
                    if not keep:
                        for p in (root/component).iterdir():p.unlink()
                before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
                result=gate.inspect_materials(root)
                self.assertFalse(result['ready'])
                self.assertEqual(before,{str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()})
                for component,keep in zip(gate.PROTOCOLS,available):
                    if not keep:self.assertTrue(any(e.startswith(component+': missing') for e in result['errors']))

    def test_every_missing_material_and_unknown_protocol_field_is_rejected(self):
        for component,name in itertools.product(gate.PROTOCOLS,gate.REQUIRED):
            with self.subTest(component=component,name=name),tempfile.TemporaryDirectory() as t:
                root=Path(t);self.fixture(root);(root/component/name).unlink()
                self.assertTrue(any(f'{component}: missing {name}' in e for e in gate.inspect_materials(root)['errors']))
        for component,path in gate.PROTOCOLS.items():
            protocol=json.loads(path.read_text());protocol['unreviewed_field']=123
            with self.assertRaisesRegex(ValueError,'unclassified'):
                gate.semantic_hash(component,protocol)

if __name__=='__main__':unittest.main()
