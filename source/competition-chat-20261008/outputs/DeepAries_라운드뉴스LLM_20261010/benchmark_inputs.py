"""Identical frozen account-independent input for every experimental strategy."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def enrich(o,context_dir):
    path=ROOT/'inputs'/(o['round_id']+'_price_only.json')
    value=json.loads(path.read_text())['observation']
    return dict(value,**{k:o[k] for k in ('cash','shares','decision_clock') if k in o})
