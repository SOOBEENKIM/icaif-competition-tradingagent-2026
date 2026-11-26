"""Director-chosen DAG, adaptive bounded parallelism, no second research loop."""
from pathlib import Path
import re

ROLES = {
    'literature': 'Read primary papers/code; map methodology to the registered target and folds. No market/news data collection, fitting, code edits or candidate selection from stress data.',
    'model': 'Implement only in this isolated proposal directory. Preserve clock, folds, costs and evaluation. Do not run fitting/backtests or edit the live project. Produce a proposal, not a promoted model.',
    'experiment': 'Execute a director-registered, independently reviewed driver through the resource/budget gate. Never launch research commands from a Codex shell or silently change hyperparameters.',
    'analyst': 'Read only sealed, completed results. Compare fixed cohorts, exposure, costs and ablations. Report failures and uncertainty. Do not fit, edit strategy, cherry-pick seed or use stress results for tuning.',
    'reviewer': 'Fresh independent review. Inspect the exact proposal/result digest, causality, purged folds, registered budget, ablations and reproducibility. Approve/reject with concrete evidence; never implement or train the candidate yourself.'
}
TRIGGERS = {'methodology_gap','independent_review','independent_hypotheses','ablation_analysis','repeated_failure'}
ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')

def validate(spec):
    if not ID.fullmatch(spec.get('id','')):
        raise ValueError('invalid bundle ID')
    tasks = spec.get('tasks',[])
    if not tasks or len(tasks)>12:
        raise ValueError('bundle requires 1..12 bounded tasks')
    if not isinstance(spec.get('max_elapsed_seconds',3600),int) or not 1 <= spec.get('max_elapsed_seconds',3600) <= 10800:
        raise ValueError('bundle timeout must be 1..10800 seconds')
    ids = [t.get('id','') for t in tasks]
    if len(set(ids)) != len(ids) or not all(ID.fullmatch(x) for x in ids):
        raise ValueError('duplicate or invalid task IDs')
    for t in tasks:
        if t.get('role') not in ROLES:
            raise ValueError('unknown role')
        if not isinstance(t.get('description'),str) or not t['description'].strip():
            raise ValueError('task description required')
        if any(d not in ids or d==t['id'] for d in t.get('depends_on',[])):
            raise ValueError('invalid task dependency')
        if t.get('role')=='reviewer' and not t.get('depends_on') and not t.get('inputs'):
            raise ValueError('reviewer needs an exact proposal or explicit immutable input')
        if not isinstance(t.get('timeout_seconds',600),int) or not 1 <= t.get('timeout_seconds',600) <= (10800 if t['role']=='experiment' else 1800):
            raise ValueError('worker timeout outside bounds')
        if not isinstance(t.get('inputs',{}),dict) or len(t.get('inputs',{}))>12:
            raise ValueError('inputs must be a bounded mapping')
        if any(not isinstance(n,str) or not isinstance(p,str) for n,p in t.get('inputs',{}).items()):
            raise ValueError('input paths must be strings')
    pending = set(ids)
    done = set()
    while pending:
        ready = {t['id'] for t in tasks if t['id'] in pending and set(t.get('depends_on',[])) <= done}
        if not ready:
            raise ValueError('cyclic dependencies')
        done.update(ready);pending -= ready
    if spec.get('uses_stress_for_tuning',False):
        raise ValueError('stress data must not be used for adaptive tuning')
    return spec

def plan(spec, memory_gib=None, legacy_busy=False):
    validate(spec)
    requested = int(spec.get('max_workers',2))
    if requested<1 or requested>3:
        raise ValueError('director worker count must be within 1..3')
    recognized = set(spec.get('reasons',[])) & TRIGGERS
    useful = bool(recognized) and (len(spec['tasks'])>=2 or 'independent_review' in recognized)
    cap = 2 if memory_gib is None or memory_gib<=16 else 3
    if memory_gib is not None and memory_gib<8:
        cap=1
    if legacy_busy:
        cap=min(cap,2)
    width = min(requested,cap,len(spec['tasks'])) if useful else 1
    return {'use_ruflo':useful,'max_workers':width,'reasons':sorted(recognized),
            'legacy_busy':legacy_busy,'experiment_slots':0 if legacy_busy else 1,
            'scientific_state_owner':'existing autonomous cycle / dot',
            'promotion_owner':'dot','fallback':'same DAG sequential; no experiment replay'}

def within(path, root):
    p,r=Path(path).resolve(),Path(root).resolve()
    if not p.is_relative_to(r):
        raise ValueError('path escapes allowed root: '+str(p))
    return p
