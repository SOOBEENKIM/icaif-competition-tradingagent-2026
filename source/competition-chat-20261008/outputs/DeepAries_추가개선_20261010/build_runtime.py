from pathlib import Path
import shutil,json,hashlib,sys
ROOT=Path(__file__).resolve().parent;PREP=ROOT.parent/'DeepAries_본대회준비_20261010';DEST=ROOT/'runtime';DEST.mkdir(exist_ok=True)
if not (DEST/'agent').exists():shutil.copytree(PREP/'agent',DEST/'agent',ignore=shutil.ignore_patterns('__pycache__','manual_private','private','*.pyc'))
for f in ['official_runner.py','official_background.py','test_official_runner.py']:
 s=(PREP/f).read_text()
 if f=='official_runner.py':s=s.replace("CREDENTIALS=ROOT.parent/'DeepAries_지속개선/agent/manual_private/team_credentials.json'","CREDENTIALS=ROOT.parents[1]/'DeepAries_지속개선/agent/manual_private/team_credentials.json'")
 (DEST/f).write_text(s)
private=DEST/'private';private.mkdir(exist_ok=True);private.chmod(0o700)
config=private/'runtime_secrets.json'
if not config.exists():config.symlink_to(PREP/'private/runtime_secrets.json')
(DEST/'agent/neural_policy.py').write_text((PREP/'agent/policy.py').read_text())
# Input-only context, never import old decisions, checkpoint or account state.
source=PREP/'private/official/dry_run/context'
if source.exists():
 for name in ['daily_history.csv','hourly_history.csv']:shutil.copy2(source/name,DEST/'agent/context'/name)
sys.path.insert(0,str(ROOT));from llm_prompt_v3 import PROMPT
s=(PREP/'agent/llm_signal.py').read_text();start=s.index('PROMPT = ');end=s.index('\nREGIMES=',start);s=s[:start]+'PROMPT = '+repr(PROMPT)+s[end:]
s=s.replace("            for i in range(30)]","            for i in range(30)]",1)
s=s.replace("    return [{'asset_id':i,", "    rows=[{'asset_id':i,",1)
s=s.replace("            for i in range(30)]\n\ndef validate", "            for i in range(30)]\n    for r in rows:\n        i=r['asset_id'];r['facts'][f'a{i}_sign_pattern']=''.join('Z' if abs(r['facts'][f'a{i}_m{k}'])<=1e-6 else 'P' if r['facts'][f'a{i}_m{k}']>0 else 'N' for k in [5,20,60])\n    return rows\n\ndef validate",1)
s=s.replace("    return sorted(rows,key=lambda x:x['asset_id'])", "    for r in rows:\n        i=r['asset_id'];pattern=facts[i]['facts'][f'a{i}_sign_pattern'];regime={'PPP':'stable_trend','NNN':'stable_trend','NPP':'reversal','PNN':'reversal'}.get(pattern,'unclear');confidence='low' if 'Z' in pattern else 'high' if regime!='unclear' else 'medium'\n        if r['regime']!=regime or r['confidence']!=confidence:raise ValueError('LLM truth-table mismatch')\n        required={f'a{i}_m{k}' for k in [5,20,60]}\n        if not required.issubset(set(r['evidence_ids'])):raise ValueError('LLM omits momentum evidence')\n    return sorted(rows,key=lambda x:x['asset_id'])")
(DEST/'agent/llm_signal.py').write_text(s)
s=(PREP/'agent/context.py').read_text();s=s.replace(" return dict(obs,deep_X=", " recent_log_mean=np.log(C[20:]/C[:-20])[-60:].mean(0)\n recent_daily_returns=np.diff(np.log(C),axis=0)[-126:]\n return dict(obs,recent_prior_log_mean20=recent_log_mean.tolist(),recent_prior_window=60,recent_prior_last_session=dates[-1],recent_daily_returns=recent_daily_returns.tolist(),deep_X=")
(DEST/'agent/context.py').write_text(s)
cfg=json.loads((PREP/'agent/model_config.json').read_text());cfg.update(llm_enabled=True,prior_blend=.25,prior_unit='20-session log-space posterior then expm1',recent_covariance_blend=0.,recent_covariance_window=126,budget=1.,risk=.5,candidate_version='causal_prior_v1',llm_role='bounded numeric regime classifier; deterministic equivalent fallback; no unique alpha claim')
for k in ['candidate_checkpoint','head_horizon','head_blend']:cfg.pop(k,None)
(DEST/'agent/model_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
manifest={str(p.relative_to(DEST)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (DEST/'agent').rglob('*') if p.is_file() and p.suffix in ['.py','.pt','.json']}
(ROOT/'runtime_build_manifest.json').write_text(json.dumps(dict(original_artifacts_preserved=True,secret_file_copied=False,original_model_sha256=hashlib.sha256((PREP/'agent/model.pt').read_bytes()).hexdigest(),files=manifest),indent=2)+'\n')
print(json.dumps(dict(event='isolated_runtime_built',private_configuration='local reference only',uploads=0)))
