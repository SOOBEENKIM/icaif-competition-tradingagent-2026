"""Live-only source adapter and complete policy checkpoint. No replay archives."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from candidate_policy import CandidateAgent,ROOT
from aligned_source import build_feature_bars,SYMBOLS
from partial_source import build_partial

class LiveSource:
    def __init__(self,agent,partial=False):self.agent=agent;self.partial=partial
    def enrich(self,o):
        folder=self.agent.source_folder;context=self.agent.context_folder
        if folder is None or context is None:raise ValueError('Live source/context not bound')
        daily=pd.read_csv(Path(context)/'daily_history.csv',dtype={'session_date':str});past=daily[daily.session_date<o['session_date']]
        if past.empty:raise ValueError('No past completed daily source')
        day=past.session_date.max();prev=past[past.session_date==day]
        if prev.symbol.duplicated().any() or set(prev.symbol)!=set(SYMBOLS):raise ValueError('Invalid live previous close universe')
        prev=prev.set_index('symbol').reindex(SYMBOLS);bars={s:[] for s in SYMBOLS}
        for s in SYMBOLS:
            p=Path(folder)/f"{o['round_id']}_{s}.json"
            if not p.exists():continue
            v=json.loads(p.read_text())
            if v.get('symbol')!=s or pd.Timestamp(v['received_at_utc'])>pd.Timestamp(o['as_of']):raise ValueError('Live source identity/receipt mismatch')
            bars[s]=v.get('bars',[])
        source=dict(o,aligned_expected_previous_session=day)
        result=build_partial(source,bars,prev.close.to_numpy()) if self.partial else build_feature_bars(source,bars,prev.close.to_numpy(),prev.volume.to_numpy())
        return dict(o,**result)

class LiveAgent:
    def __init__(self,variant):
        self.source_folder=None;self.context_folder=None
        self.policy=CandidateAgent(variant,source_factory=lambda:LiveSource(self),partial_source_factory=lambda:LiveSource(self,True))
    @property
    def config(self):return self.policy.core.config
    def __getattr__(self,name):
        if name in ['first','peak','next_clock','startup_state']:return getattr(self.policy.core,name)
        raise AttributeError(name)
    def __setattr__(self,name,value):
        if name in ['first','peak','next_clock','startup_state'] and 'policy' in self.__dict__:setattr(self.policy.core,name,value)
        else:object.__setattr__(self,name,value)
    def decide(self,o):return self.policy.decide(o)
    def export_state(self):return self.policy.export_state()
    def restore_state(self,state):self.policy.restore_state(state)
    def observe_execution(self,detail):
        execution=detail.get('execution')
        if not execution:return False
        if execution.get('round_id')!=detail['round']['id']:raise ValueError('Execution round mismatch')
        if execution.get('decision_status') not in ('TRADE','EXECUTED','REBALANCED'):
            # Status strings vary across server versions; a nonzero notional
            # still requires an executed selected decision in the same round.
            eligible=any(d.get('selection_status')=='SELECTED' and d.get('execution_status')=='EXECUTED' for d in detail.get('decisions',[]))
            if not eligible and float(execution['traded_notional'])>0:raise ValueError('Unconfirmed execution receipt')
        self.policy.observe_fill(execution['round_id'],execution['executed_at'],float(execution['nav_before']),float(execution['traded_notional']))
        return True

def promotion_gate(candidate,upload):
    if not upload:return
    path=ROOT/'DEPLOYMENT_CERTIFICATE.json'
    if not path.exists():raise ValueError('No verified candidate certificate; uploads disabled')
    cert=json.loads(path.read_text());comparison=json.loads((ROOT/'COMPARISON.json').read_text())
    if cert.get('candidate')!=candidate or candidate not in comparison['metric_qualified']:raise ValueError('Performance gates not passed; uploads disabled')
    if not all(cert.get(k) for k in ['replay_verified','live_adapter_parity','restart_verified','all_105_windows_verified','read_only_server_dry_run_verified']):raise ValueError('Deployment verification incomplete; uploads disabled')
    agent=CandidateAgent(candidate)
    if cert.get('artifact_identity')!=agent.artifact_identity():raise ValueError('Certified inference artifact changed; uploads disabled')
