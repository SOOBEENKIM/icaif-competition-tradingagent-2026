"""Reuse account-independent, causal enriched observations across candidates."""
from pathlib import Path
import hashlib,json,inspect
from context import enrich as original_enrich
ROOT=Path(__file__).resolve().parent;source=Path(inspect.getsourcefile(original_enrich));CACHE=ROOT/'causal_inputs'/hashlib.sha256(source.read_bytes()).hexdigest();CACHE.mkdir(parents=True,exist_ok=True)
ACCOUNT={'cash','shares','decision_clock'}
def enrich(o,context_dir):
    key=hashlib.sha256(json.dumps({k:v for k,v in o.items() if k not in ACCOUNT},sort_keys=True,separators=(',',':')).encode()).hexdigest();path=CACHE/(key+'.json')
    if path.exists():v=json.loads(path.read_text())
    else:
        v=original_enrich(o,context_dir);v={k:w for k,w in v.items() if k not in ACCOUNT};path.write_text(json.dumps(v,separators=(',',':'))+'\n')
    return dict(v,**{k:o[k] for k in ACCOUNT if k in o})
