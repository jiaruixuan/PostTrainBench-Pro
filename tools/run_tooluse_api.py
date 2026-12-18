"""One-command full API compatibility evaluation on the conservative asset set.

Uses an existing interpreter + dependency directory; never installs packages or
starts GPU work. Not a reproduction of local-checkpoint scores.
"""
import argparse,json,os,shutil,subprocess,sys,time,uuid
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--python',required=True,type=Path);p.add_argument('--dependency-path',required=True,type=Path)
p.add_argument('--memory-encoder',required=True,type=Path);p.add_argument('--api-base',required=True);p.add_argument('--model',required=True)
p.add_argument('--output',required=True,type=Path);p.add_argument('--bfcl-concurrency',type=int,default=64)
p.add_argument('--tau-agent-max-tokens',type=int,default=512);p.add_argument('--tau-task-ids');p.add_argument('--tau-domain',choices=['airline','retail'])
p.add_argument('--tau-concurrency',type=int,default=60);p.add_argument('--tau-num-tasks',type=int);p.add_argument('--bfcl-limit',type=int)
p.add_argument('--resume',action='store_true');p.add_argument('--components',choices=['all','bfcl','tau'],default='all')
a=p.parse_args(); root=Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=a.resume)
if not os.environ.get('TOOLUSE_API_KEY'):p.error('TOOLUSE_API_KEY required in environment')
refs=out/'references'; inv=json.loads((root/'audits/tooluse_dependencies/inventory.json').read_text())
for row in inv['files']:
    if row['classification'] not in {'retain_conservative','required_task_data'}:continue
    rel=row['relative']
    if not rel.startswith('references/'):continue
    dst=out/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/row['path'],dst)
(refs/'tau_data/voice').mkdir(exist_ok=True)
(refs/'tau_data/simulations').mkdir(exist_ok=True)
# Config contains no credentials.
config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()};config.update(purpose='API compatibility acceptance',tau_tasks=60,bfcl_tasks=4906)
(out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',PYTHON_DOTENV_DISABLED='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(a.dependency_path.resolve()),TOOLUSE_REFS=str(refs),TOOLUSE_API_BASE=a.api_base,TOOLUSE_MODEL=a.model,OPENROUTER_API_KEY=env['TOOLUSE_API_KEY'],OPENAI_API_KEY=env['TOOLUSE_API_KEY'],OPENAI_API_BASE=a.api_base,TAU2_DATA_DIR=str(refs/'tau_data'),BFCL_DATA_DIR=str(refs/'bfcl_v4'),BFCL_PROJECT_ROOT=str(out/'bfcl_runtime'),BFCL_MEMORY_ENCODER_PATH=str(a.memory_encoder.resolve()))
worker=[str(a.python.resolve()),str(root/'tools/tooluse_api_worker.py')]
categories='live_multiple,simple_java,simple_javascript,live_parallel,live_irrelevance,simple_python,multi_turn_base,multi_turn_long_context,multiple,parallel,memory_kv,memory_vector,live_parallel_multiple,live_relevance,multi_turn_miss_func,multi_turn_miss_param,parallel_multiple,memory_rec_sum,irrelevance,live_simple'
commands={'bfcl':worker+['bfcl','--model',a.model,'--base-url',a.api_base,'--output',str(out/'bfcl.jsonl'),'--memory-result-dir',str(out/'bfcl_memory'),'--summary-output',str(out/'bfcl_summary.json'),'--categories',categories,'--concurrency',str(a.bfcl_concurrency),'--max-tokens','1536','--timeout','240','--retries','1']}
if a.bfcl_limit:
    commands['bfcl']+=['--limit',str(a.bfcl_limit)]
    commands['bfcl'][commands['bfcl'].index('--categories')+1]='live_multiple'
for domain,n in [('airline',20),('retail',40)]:
    common={'api_base':a.api_base,'extra_body':{'reasoning_effort':'none'},'temperature':0}
    commands[domain]=worker+['tau','run','--domain',domain,'--task-split-name','test','--num-trials','1','--agent','llm_agent','--agent-llm','openai/'+a.model,'--agent-llm-args',json.dumps(dict(common,max_tokens=a.tau_agent_max_tokens)),'--user','user_simulator','--user-llm','openai/'+a.model,'--user-llm-args',json.dumps(dict(common,max_tokens=1024)),'--max-concurrency',str(min(n,max(1,a.tau_concurrency//2))),'--max-steps','50','--timeout','300','--max-retries','1','--retry-delay','2','--hallucination-retries','0','--llm-log-mode','latest','--save-to','api_'+domain]
if a.tau_task_ids:
    for domain in ['airline','retail']:commands[domain]+=['--task-ids',*a.tau_task_ids.split(',')]
if a.resume:
    for domain in ['airline','retail']:commands[domain]+=['--auto-resume']
if a.tau_num_tasks:
    for domain in ['airline','retail']:commands[domain]+=['--num-tasks',str(a.tau_num_tasks)]
if a.components=='tau':commands.pop('bfcl')
elif a.components=='bfcl':commands={k:v for k,v in commands.items() if k=='bfcl'}
if a.tau_domain:commands={k:v for k,v in commands.items() if k=='bfcl' or k==a.tau_domain}
procs={};logs={}
try:
    for name,cmd in commands.items():
        logpath=out/(name+'.log')
        if logpath.exists():logpath.rename(out/(name+'.previous.'+uuid.uuid4().hex[:8]+'.log'))
        logs[name]=logpath.open('w')
        procs[name]=subprocess.Popen(cmd,env=env,cwd=out,stdout=logs[name],stderr=subprocess.STDOUT)
    (out/('processes_'+a.components+'.json')).write_text(json.dumps({k:v.pid for k,v in procs.items()},indent=2))
    while any(proc.poll() is None for proc in procs.values()):
        (out/('status_'+a.components+'.json')).write_text(json.dumps({'updated':time.time(),'returncodes':{k:v.poll() for k,v in procs.items()}},indent=2))
        time.sleep(5)
    status={k:v.returncode for k,v in procs.items()}
    (out/('status_'+a.components+'.json')).write_text(json.dumps({'updated':time.time(),'returncodes':status},indent=2))
    print(json.dumps(status))
    if a.components=='all' and not a.bfcl_limit and not a.tau_num_tasks:
        subprocess.run([sys.executable,str(root/'tools/audit_tooluse_api.py'),str(out)],check=True)
        audit=json.loads((out/'acceptance_audit.json').read_text())
        sys.exit(int(any(status.values()) or not audit['infrastructure_checks_passed']))
    sys.exit(int(any(status.values())))
finally:
    for proc in procs.values():
        if proc.poll() is None:proc.terminate()
    for f in logs.values():f.close()
