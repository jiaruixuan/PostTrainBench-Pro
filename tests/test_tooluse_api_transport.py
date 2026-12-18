import io
import json
import os
from pathlib import Path
import runpy
import sys
import unittest
import tempfile
from unittest.mock import patch
import urllib.request

WORKER=Path(__file__).resolve().parents[1]/'tools/tooluse_api_worker.py'

class ApiTransportTest(unittest.TestCase):
    def test_invalid_tool_name_is_reversibly_mapped_without_argument_change(self):
        sent=[]
        def server(req,**kwargs):
            payload=json.loads(req.data);sent.append(payload)
            alias=payload['tools'][0]['function']['name']
            self.assertNotEqual(alias,'math.add')
            self.assertRegex(alias,r'^[A-Za-z0-9_-]+$')
            self.assertEqual(payload['messages'][0]['tool_calls'][0]['function']['name'],alias)
            return io.BytesIO(json.dumps({'choices':[{'message':{'tool_calls':[{'function':{'name':alias,'arguments':'{"x":1}'}}]}}]}).encode())
        def runner(*args,**kwargs):
            payload={'tools':[{'type':'function','function':{'name':'math.add','parameters':{'type':'object'}}}], 'messages':[{'role':'assistant','tool_calls':[{'function':{'name':'math.add','arguments':'{"x":1}'}}]}]}
            req=urllib.request.Request('http://example.invalid/v1/chat/completions',data=json.dumps(payload).encode())
            with urllib.request.urlopen(req) as response:body=json.load(response)
            self.assertEqual(body['choices'][0]['message']['tool_calls'][0]['function'],{'name':'math.add','arguments':'{"x":1}'})
            self.assertEqual(sent[0]['tools'][0]['function']['parameters'],{'type':'object'})
            payload['messages']=[{'role':'assistant','tool_calls':[{'id':'one','function':{'name':'math.add','arguments':'{"x":1}'}},{'id':'two','function':{'name':'math.add','arguments':'{"x":2}'}}]},{'role':'tool','tool_call_id':'one','content':'original result'},{'role':'user','content':'next turn'}]
            req=urllib.request.Request('http://example.invalid/v1/chat/completions',data=json.dumps(payload).encode())
            actual=json.loads(req.data)['messages']
            self.assertEqual(actual[1],payload['messages'][1])
            self.assertEqual(actual[2]['tool_call_id'],'two')
            self.assertIn('No execution result',actual[2]['content'])
            self.assertEqual(actual[3],payload['messages'][2])
            # Already matched histories must not acquire synthetic replies.
            payload['messages']=actual
            req=urllib.request.Request('http://example.invalid/v1/chat/completions',data=json.dumps(payload).encode())
            self.assertEqual(json.loads(req.data)['messages'],actual)
        original_init=urllib.request.Request.__init__
        try:
            with tempfile.TemporaryDirectory() as temp, patch.object(Path,'cwd',return_value=Path(temp)), patch.dict(os.environ,{'TOOLUSE_REFS':'/unused','TOOLUSE_API_BASE':'http://example.invalid/v1','TOOLUSE_MODEL':'test','TOOLUSE_API_KEY':'private-test-key'}), patch.object(sys,'argv',['worker','bfcl']),patch.object(urllib.request,'urlopen',server),patch.object(runpy,'run_path',runner):
                exec(compile(WORKER.read_text(),str(WORKER),'exec'),{'__name__':'__main__'})
        finally:urllib.request.Request.__init__=original_init

if __name__=='__main__':unittest.main()
