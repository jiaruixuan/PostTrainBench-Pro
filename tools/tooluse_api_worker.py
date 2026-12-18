"""API-only compatibility worker; secrets come only from environment."""
import os,sys,json,runpy,urllib.request,urllib.error,uuid,re,hashlib,io
from pathlib import Path
refs=Path(os.environ['TOOLUSE_REFS']); mode=sys.argv.pop(1)
base=os.environ['TOOLUSE_API_BASE'];model=os.environ['TOOLUSE_MODEL']
if mode=='bfcl':
    original=urllib.request.Request.__init__
    def request(self,url,*args,**kwargs):
        original(self,url,*args,**kwargs)
        if str(url).startswith(base+'/'):
            payload=json.loads(self.data)
            names=[t.get('function',{}).get('name','') for t in payload.get('tools',[])]
            aliases={n:'bfcl_'+hashlib.sha256(n.encode()).hexdigest()[:24] for n in names if not re.fullmatch(r'[a-zA-Z0-9_-]+',n)}
            self.tool_aliases={v:k for k,v in aliases.items()}
            for tool in payload.get('tools',[]):
                fn=tool.get('function',{});fn['name']=aliases.get(fn.get('name'),fn.get('name'))
            for msg in payload.get('messages',[]):
                if 'name' in msg:msg['name']=aliases.get(msg['name'],msg['name'])
                for call in msg.get('tool_calls',[]) or []:
                    fn=call.get('function',{});fn['name']=aliases.get(fn.get('name'),fn.get('name'))
            # BFCL can skip execution after a decode failure, then move to the
            # next user turn. Native tools APIs require a response for every ID.
            # Preserve existing results and explicitly report the absent result.
            repaired=[];pending={};missing=[]
            def close_pending():
                for call_id, name in pending.items():
                    repaired.append({'role':'tool','tool_call_id':call_id,'content':'Error: No execution result was returned by the evaluation runner for this tool call.'})
                    missing.append({'tool_call_id':call_id,'tool_name':name})
                pending.clear()
            for msg in payload.get('messages',[]):
                if msg.get('role')!='tool':close_pending()
                repaired.append(msg)
                if msg.get('role')=='assistant':
                    pending.update({call['id']:call.get('function',{}).get('name') for call in msg.get('tool_calls',[]) or [] if call.get('id')})
                elif msg.get('role')=='tool':pending.pop(msg.get('tool_call_id'),None)
            close_pending()
            payload['messages']=repaired
            if missing:
                diagnostic=Path.cwd()/'missing_tool_results';diagnostic.mkdir(exist_ok=True)
                (diagnostic/(uuid.uuid4().hex+'.json')).write_text(json.dumps({'reason':'Runner supplied no matching tool result; inserted explicit error, not a successful result','calls':missing},indent=2))
            self.data=json.dumps(payload).encode()
    urllib.request.Request.__init__=request
    original_open=urllib.request.urlopen
    def urlopen(*args,**kwargs):
        try:
            response=original_open(*args,**kwargs)
            aliases=getattr(args[0],'tool_aliases',{}) if args else {}
            if not aliases:return response
            with response:
                payload=json.load(response)
            for choice in payload.get('choices',[]):
                for call in choice.get('message',{}).get('tool_calls',[]) or []:
                    fn=call.get('function',{});fn['name']=aliases.get(fn.get('name'),fn.get('name'))
            return io.BytesIO(json.dumps(payload).encode())
        except urllib.error.HTTPError as exc:
            detail=exc.read(2048).decode(errors='replace').replace(os.environ.get('TOOLUSE_API_KEY','<absent>'),'[redacted]')
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from None
    urllib.request.urlopen=urlopen
    runpy.run_path(str(refs/'tool_runtime/work-daily/20260628/run_bfcl_qwen_native_tools_profiled.py'),run_name='__main__')
else:
    sys.path.insert(0,str(refs/'tau3_bench_eval/src'))
    import litellm
    original_completion=litellm.completion
    def completion(*args,**kwargs):
        kwargs['model']='openai/'+model
        kwargs['api_base']=base
        response=original_completion(*args,**kwargs)
        # Preserve malformed model tool output as diagnostic evidence, not a rewrite.
        for choice in response.choices:
            for call in choice.message.tool_calls or []:
                try:json.loads(call.function.arguments)
                except (ValueError,TypeError):
                    diagnostic=Path.cwd()/'invalid_tool_arguments';diagnostic.mkdir(exist_ok=True)
                    (diagnostic/(uuid.uuid4().hex+'.json')).write_text(json.dumps({'model':model,'finish_reason':choice.finish_reason,'tool_name':call.function.name,'arguments':call.function.arguments},ensure_ascii=False,indent=2))
        return response
    litellm.completion=completion
    import tau2.config as config
    args={'temperature':0,'max_tokens':1024,'api_base':base,'extra_body':{'reasoning_effort':'none'}}
    config.DEFAULT_LLM_NL_ASSERTIONS='openai/'+model
    config.DEFAULT_LLM_NL_ASSERTIONS_ARGS=dict(args)
    config.DEFAULT_LLM_EVAL_USER_SIMULATOR='openai/'+model
    config.DEFAULT_LLM_ENV_INTERFACE='openai/'+model
    config.DEFAULT_LLM_ENV_INTERFACE_ARGS=dict(args)
    runpy.run_module('tau2.cli',run_name='__main__')
