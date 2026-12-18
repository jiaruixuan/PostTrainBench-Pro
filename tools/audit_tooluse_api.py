"""Check result completeness and infrastructure errors, independently of scores."""
import argparse,json,collections
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--tau-run',type=Path);p.add_argument('--output',type=Path);a=p.parse_args();root=a.run; tau_root=a.tau_run or root
if a.tau_run and not a.output:p.error('--tau-run requires --output to preserve the original audit')
rows=[];malformed_lines=0
if (root/'bfcl.jsonl').exists():
 for line in (root/'bfcl.jsonl').read_text().splitlines():
  try:rows.append(json.loads(line))
  except json.JSONDecodeError:malformed_lines+=1
scored=[r for r in rows if r.get('scored',True)]
ids=[r['id'] for r in scored]
errors=[r for r in rows if r.get('error_type')=='RUNNER_ERROR']
result={'bfcl':{'scored_rows':len(scored),'unique_scored_ids':len(set(ids)),'expected':4906,'prerequisite_rows':len(rows)-len(scored),'runner_errors':len(errors),'error_examples':[{'id':r['id'],'note':r.get('note')} for r in errors[:5]],'correct':sum(bool(r.get('ok')) for r in scored)},'tau':{},'billing_cost_known':False,'scope':'API-mode acceptance, not local GPU or container acceptance'}
for domain,n in [('airline',20),('retail',40)]:
 path=tau_root/'references/tau_data/simulations'/('api_'+domain)/'results.json'
 if path.exists():
  data=json.loads(path.read_text());sims=data.get('simulations',[])
 else:sims=[]
 failures=[]
 for s in sims:
  if s.get('error') or s.get('termination_reason') in ['error','timeout','max_retries','infrastructure_error'] or s.get('reward_info') is None:
   failures.append({'task_id':s.get('task_id'),'termination':s.get('termination_reason'),'error':s.get('error') or (s.get('info') or {}).get('error'),'error_type':(s.get('info') or {}).get('error_type')})
 result['tau'][domain]={'finished':len(sims),'expected':n,'unique_task_ids':len({s.get('task_id') for s in sims}),'terminations':dict(collections.Counter(s.get('termination_reason') for s in sims)),'missing_reward_or_execution_errors':failures,'reward_sum':sum((s.get('reward_info') or {}).get('reward',0) or 0 for s in sims)}
expected_path=Path(__file__).resolve().parents[1]/'audits/tooluse_dependencies/bfcl_with_dependencies_probe.json'
expected_categories=json.loads(expected_path.read_text())['categories']
actual_categories=dict(collections.Counter(r.get('category') for r in scored))
result['bfcl']['category_counts_match']=actual_categories==expected_categories
result['bfcl']['malformed_result_lines']=malformed_lines
result['bfcl']['expected_prerequisites']=111
result['sources']={'bfcl':str(root.resolve()),'tau':str(tau_root.resolve())}
config_path=tau_root/'config.json'
result['tau_agent_max_tokens']=json.loads(config_path.read_text()).get('tau_agent_max_tokens') if config_path.exists() else None
result['complete']=len(rows)-len(scored)==111 and len({r['id'] for r in rows})==5017 and malformed_lines==0 and result['bfcl']['category_counts_match'] and len(ids)==len(set(ids))==4906 and all(v['finished']==v['unique_task_ids']==v['expected'] for v in result['tau'].values())
result['infrastructure_checks_passed']=result['complete'] and not errors and all(not v['missing_reward_or_execution_errors'] for v in result['tau'].values())
(a.output or root/'acceptance_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
