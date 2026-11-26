"""Precompute source-only features once, independent of model or future outcomes."""
from pathlib import Path
import json,collections
from aligned_head import ReplayAlignedSource
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
source=ReplayAlignedSource();snapshots=json.loads((WS/'work/deeparies_joint_v2/mock/snapshots.json').read_text());live=[json.loads(p.read_text())['observation'] for p in (ROOT.parent/'DeepAries_지속개선/agent/manual_private/validation/rounds').glob('*/trace.json')]
rows=[]
for o in list(snapshots.values())+live:
    obs=source.enrich(o);rows.append(dict(round_id=o['round_id'],status=obs['aligned_status'],reason=obs.get('aligned_reason')))
report=dict(observations=len(rows),counts=dict(collections.Counter(r['status'] for r in rows)),unavailable=[r for r in rows if r['status']!='ok'],labels_used=False,future_execution_prices_read=False,uploads=0)
(ROOT/'aligned_replay_input_coverage.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
