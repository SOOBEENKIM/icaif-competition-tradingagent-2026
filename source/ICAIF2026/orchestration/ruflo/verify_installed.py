import json, pathlib, sys, subprocess, importlib.util, time
root=pathlib.Path(sys.argv[1]).resolve();sys.path.insert(0,str(root))
from ruflo_client import Ruflo
from sandboxing import NODE,command,environment
from orchestrator import approval
results={}
workspace=root/'validation/mcp_persistence'
with Ruflo(root,workspace) as client:
    s=client.call('swarm_init',{'topology':'hierarchical','maxAgents':2,'config':{'autoScaling':False}})
    t=client.call('task_create',{'type':'verification','description':'Persistent coordination fixture; not a trading experiment'})
    client.call('task_update',{'taskId':t['taskId'],'status':'completed','progress':100})
    try: client.call('agent_execute',{})
    except PermissionError: results['anthropic_executor_denied']=True
with Ruflo(root,workspace) as client:
    persisted=client.call('task_status',{'taskId':t['taskId']})
    results['persistent_task_after_restart']=persisted.get('status')=='completed'
    results['advertised_tools']=sorted(client.rpc('tools/list')['tools'],key=lambda x:x['name'])
    results['advertised_tools']=[x['name'] for x in results['advertised_tools']]
payload="""const t=require('./runtime/node_modules/toml');const result={version:require('./runtime/node_modules/toml/package.json').version};result.basic=t.parse('x=3').x===3;try{t.parse('x='+ '['.repeat(600)+'0'+']'.repeat(600));result.depth=false;}catch(e){result.depth=/nesting depth/.test(e.message)};try{t.parse('__proto__.polluted = true')}catch(e){};result.no_prototype_pollution=({}).polluted===undefined;console.log(JSON.stringify(result));"""
p=subprocess.run(command(root,[NODE,'-e',payload]),cwd=root,env=environment(root),capture_output=True,text=True,timeout=10)
results['toml_patch']=json.loads(p.stdout);assert results['toml_patch']['version']=='4.2.0' and all(v for k,v in results['toml_patch'].items() if k!='version')
run=root/'runs/real_codex_adapter_smoke_v1'
if run.exists():
    handoff=json.loads((run/'handoff.json').read_text());rows=handoff['jobs']
    exports=run/'workers/writer/export'
    from worker import digest
    results['real_codex_review_approved']=approval(digest(exports),rows['independent_reviewer'],'writer')
    path=exports/'proposal/weights.py';spec=importlib.util.spec_from_file_location('fixture_weights',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    f=mod.validate_weights;valid=[1.0]+[0.0]*30
    cases=[(valid,True),([1/31]*31,True),([False]+valid[1:],False),(['1']+valid[1:],False),([float('nan')]+valid[1:],False),([float('inf')]+valid[1:],False),([float('-inf')]+valid[1:],False),([-1]+valid[1:],False),(valid[:-1],False),(valid+[0],False),([0]*31,False),(None,False)]
    assert all(f(x)==expected for x,expected in cases)
    results['generated_fixture_behavior_cases_passed']=len(cases)
    results['actual_codex_workers']=len(rows)
    results['process_ids']=[json.loads(r['result'])['pid'] for r in rows.values()]
results['status']='PASS'
(root/'verification_real.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
print(json.dumps(results,ensure_ascii=False,indent=2))
