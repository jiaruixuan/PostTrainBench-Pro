"""Check independent chains overlap while each stateful chain stays ordered."""
import ast
import concurrent.futures as futures
import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest

RUNNER=Path(__file__).resolve().parents[1]/'task_profiles/tooluse_bfcl_tau_v1/references/tool_runtime/work-daily/20260628/run_bfcl_qwen_native_tools_profiled.py'

class MemorySchedulingTest(unittest.TestCase):
    def test_state_chains_and_resume(self):
        tree=ast.parse(RUNNER.read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_memory_category')
        module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),function],type_ignores=[])
        entries=[{'id':f'{scene}{i}','scenario':scene} for scene in 'ab' for i in range(3)]
        reached={'a':0,'b':0};barrier=threading.Barrier(2)
        def run(handler,category,entry,*args):
            scene=entry['scenario'];i=int(entry['id'][1:])
            self.assertEqual(reached[scene],i-1)
            if i==1:barrier.wait(timeout=5)
            reached[scene]=i
            return {'id':entry['id'],'ok':True,'note':''}
        ns=dict(threading=threading,futures=futures,json=json,build_entries_for_generation=lambda *a:entries,keep_id_for_mod=lambda *a:True,load_dataset_entry=lambda *a,**kw:entries,load_aligned_ground_truth_by_prompt_id=lambda *a:{},is_memory_prereq=lambda x:False,run_scored_one=run,write_row=lambda f,r:f.write(json.dumps(r)+'\n'))
        exec(compile(ast.fix_missing_locations(module),str(RUNNER),'exec'),ns)
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            out=Path(d)/'rows';done={'a0','b0'}
            ns['run_memory_category'](SimpleNamespace(concurrency=8),None,'memory_kv',out,done,Path(d))
            rows=[json.loads(s) for s in out.read_text().splitlines()]
            self.assertEqual(len(rows),4);self.assertEqual(reached,{'a':2,'b':2})
            self.assertEqual(done,{r['id'] for r in entries})
            entries[0]['depends_on']=['b0']
            with self.assertRaisesRegex(ValueError,'Cross-scenario'):
                ns['run_memory_category'](SimpleNamespace(concurrency=8),None,'memory_kv',out,set(),Path(d))

    def test_concurrent_category_files_remain_valid_jsonl(self):
        tree=ast.parse(RUNNER.read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='write_row')
        module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),function],type_ignores=[])
        ns=dict(_OUTPUT_LOCK=threading.Lock(),json=json,official=SimpleNamespace(json_safe=lambda x:x))
        exec(compile(ast.fix_missing_locations(module),str(RUNNER),'exec'),ns)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'rows'
            def writer(category):
                with out.open('a') as f:
                    for i in range(10):
                        ns['write_row'](f,{'id':f'{category}-{i}','payload':'x'*100000})
            with futures.ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(writer,range(3)))
            rows=[json.loads(s) for s in out.read_text().splitlines()]
            self.assertEqual(len(rows),30)
            self.assertEqual(len({r['id'] for r in rows}),30)

if __name__=='__main__':unittest.main()
