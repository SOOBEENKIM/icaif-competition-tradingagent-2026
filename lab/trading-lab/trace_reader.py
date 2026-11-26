"""Read-only, allowlisted model trace projection. No credential/decision files read."""
from pathlib import Path
import ast
import datetime as dt
import hashlib
import json
import math

DEFAULT_SOURCE = Path('/Users/soobeenkim/Documents/Codex/2026-10-08/https-app-notion-com-p-2026/outputs/DeepAries_동반하락_추가개선_20261011')
STALE_AFTER_SECONDS = 7200
ARRAYS = ('ensemble_baseline_predictions','ensemble_tree_predictions','predicted_returns','risk_graph_relative_daily_log_prediction','risk_graph_blend','risk_prediction','prior_blend','risk_tail_relative_covariance_scale')
FLAGS = ('risk_baseline_allocation_retained','risk_preserve_uncertain_startup','risk_preserve_initial_diversifier','risk_persistent_diversification_anchor','risk_forecast_days','risk_graph_label_sessions','llm_unique_alpha_claimed','risk_partial_prices_imputed','risk_future_prices_used','ensemble_status','llm_status','llm_fallback_reason','HOLD_reason','risk_all_round_reconsideration')

def _number(value):
    return float(value) if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) else None

def _stamp(value):
    try:
        parsed=dt.datetime.fromisoformat(str(value).replace('Z','+00:00'))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)
    except (ValueError,TypeError):
        return None

def _symbols(root):
    # Official sequence extracted from constant only; never import inference code.
    tree=ast.parse((root/'runtime/agent/base_optimizer.py').read_text())
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SYMBOLS' for t in node.targets):
            value=node.value
            if isinstance(value,ast.Call) and isinstance(value.func,ast.Attribute) and value.func.attr=='split' and isinstance(value.func.value,ast.Constant) and isinstance(value.func.value.value,str):
                result=value.func.value.value.split()
                if len(result)==30 and len(set(result))==30:return result
    raise ValueError('Verified official symbol sequence missing')

def _allowed(path,root):
    try:
        relative=path.resolve().relative_to((root/'runtime/private/official').resolve())
        return path.name=='trace.json' and len(relative.parts)>=3 and relative.parts[-3]=='rounds' and not path.is_symlink()
    except ValueError:
        return False

def _project(path,root,symbols):
    raw_bytes=path.read_bytes()
    raw=json.loads(raw_bytes)
    observation=raw.get('observation',{})
    answer=raw.get('answer',{})
    if not isinstance(observation,dict) or not isinstance(answer,dict):raise ValueError('Trace schema mismatch')
    detail=answer.get('detail',{})
    if not isinstance(detail,dict):raise ValueError('Trace detail schema mismatch')
    weights=answer.get('weights')
    # Do not read submission decision.json; those can contain team tokens.
    # Actual corresponding decision output is already stored at answer.weights.
    if weights is not None and (not isinstance(weights,dict) or set(weights)!=set(symbols)):raise ValueError('Trace weight universe mismatch')
    arrays={k:[_number(x) for x in detail[k]] for k in ARRAYS if isinstance(detail.get(k),list) and len(detail[k])==30}
    as_of=observation.get('as_of');when=_stamp(as_of)
    now=dt.datetime.now(dt.timezone.utc);age=max(0,(now-when).total_seconds()) if when else None
    action=answer.get('action') if answer.get('action') in ('TRADE','HOLD') else None
    assets=[]
    mask=detail.get('risk_partial_valid_mask')
    for i,symbol in enumerate(symbols):
        def at(key):return arrays.get(key,[None]*30)[i]
        assets.append({'symbol':symbol,'base_prediction':at('ensemble_baseline_predictions'),'aux_prediction':at('risk_graph_relative_daily_log_prediction'),'final_prediction':at('risk_prediction'),'target_weight':_number(weights.get(symbol)) if weights else None,'tree_prediction':at('ensemble_tree_predictions'),'post_tree_prediction':at('predicted_returns'),'graph_effective_alpha':at('risk_graph_blend'),'prior_blend':at('prior_blend'),'tail_covariance_scale':at('risk_tail_relative_covariance_scale'),'input_valid':mask[i] if isinstance(mask,list) and len(mask)==30 and isinstance(mask[i],bool) else None,'source_fields':{'base_prediction':f'answer.detail.ensemble_baseline_predictions[{i}]','aux_prediction':f'answer.detail.risk_graph_relative_daily_log_prediction[{i}]','final_prediction':f'answer.detail.risk_prediction[{i}]','target_weight':f'answer.weights.{symbol}'}})
    safe_flags={k:v for k in FLAGS if (v:=detail.get(k)) is not None and isinstance(v,(str,bool,int,float))}
    missing_arrays=[k for k in ('ensemble_baseline_predictions','risk_graph_relative_daily_log_prediction','risk_prediction') if k not in arrays]
    return {'source':str(path.relative_to(root)),'source_as_of':as_of if isinstance(as_of,str) else None,'as_of':as_of if isinstance(as_of,str) else None,'source_modified_at':dt.datetime.fromtimestamp(path.stat().st_mtime,dt.timezone.utc).isoformat(),'source_sha256':hashlib.sha256(raw_bytes).hexdigest(),'checked_at':now.isoformat(),'age_seconds':age,'stale':age is None or age>STALE_AFTER_SECONDS,'stale_after_seconds':STALE_AFTER_SECONDS,'missing':False,'missing_fields':missing_arrays,'session_date':observation.get('session_date') if isinstance(observation.get('session_date'),str) else None,'llm_status':safe_flags.get('llm_status','not_logged'),'llm_fallback_reason':safe_flags.get('llm_fallback_reason'),'action':action,'cash_weight':_number(answer.get('cash_weight')),'flags':safe_flags,'detail':'저장된 실제 모델 결정 trace. dry-run이면 체결·수익의 증거가 아님. Graph는 상대 일간 로그 수익률, 기본·최종 예측은 단순 수익률. stale은 마지막 입력 이후 경과시간 표시이며 파일 오류가 아님.','assets':assets,'historical_available_at_verified':observation.get('historical_available_at_verified') if isinstance(observation.get('historical_available_at_verified'),bool) else None,'actual_received_before_decision_verified':observation.get('actual_received_before_decision_verified') if isinstance(observation.get('actual_received_before_decision_verified'),bool) else None,'organizer_feed_verified':observation.get('organizer_feed_verified') if isinstance(observation.get('organizer_feed_verified'),bool) else None,'is_dry_run':'dry_run' in path.parts or any(p.startswith('dry_run_') for p in path.parts),'decision_source':'answer.weights; submission/credential artifacts not read','actual_llm_response':None,'prediction_units':{'base_prediction':'simple_return_1_session','aux_prediction':'relative_daily_log_return','final_prediction':'simple_return_over_forecast_days','target_weight':'NAV_fraction'}}

def read_trace(source:Path=DEFAULT_SOURCE)->dict:
    """Accept audited package root or an exact official rounds/*/trace.json path.

    Root mode selects newest valid source-as-of, then filesystem mtime. Projection
    never contains raw observations, holdings, account identifiers, API tokens,
    full LLM payloads, or submission JSON. Missing numeric fields become null.
    """
    source=Path(source)
    root=DEFAULT_SOURCE.resolve()
    if source.is_dir():
        if source.resolve()!=root:return {'missing':True,'stale':True,'source_as_of':None,'assets':[],'detail':'Unverified source directory rejected'}
        candidates=[p for p in (root/'runtime/private/official').rglob('trace.json') if _allowed(p,root)]
    else:candidates=[source] if source.exists() and _allowed(source,root) else []
    valid=[];rejected=0
    try:symbols=_symbols(root)
    except (OSError,ValueError,SyntaxError):return {'missing':True,'stale':True,'source_as_of':None,'assets':[],'detail':'Verified symbols unavailable'}
    for path in candidates:
        try:
            result=_project(path,root,symbols)
            when=_stamp(result['source_as_of'])
            valid.append(((when.timestamp() if when else -1,path.stat().st_mtime),result))
        except (OSError,ValueError,TypeError,KeyError):rejected+=1
    if not valid:return {'missing':True,'stale':True,'source_as_of':None,'assets':[],'candidate_files':len(candidates),'rejected_files':rejected,'detail':'No valid saved official trace available'}
    result=max(valid,key=lambda item:item[0])[1]
    result.update(candidate_files=len(candidates),rejected_files=rejected)
    return result

if __name__=='__main__':
    import sys
    print(json.dumps(read_trace(Path(sys.argv[1]) if len(sys.argv)>1 else DEFAULT_SOURCE),ensure_ascii=False,indent=2))
