"""Allow only the preserved pointer or the explicitly certified promotion."""
import json,hashlib
from pathlib import Path

def verify_pointer(root):
    spec=json.loads((root/'PRESERVATION_5680.json').read_text())
    active=root.parent/'ACTIVE_CANDIDATE.json'
    if hashlib.sha256(active.read_bytes()).hexdigest()==spec['active_pointer_sha256']:
        return 'original_pointer_unchanged'
    old=root/'PREVIOUS_ACTIVE_CANDIDATE.json'
    assert hashlib.sha256(old.read_bytes()).hexdigest()==spec['active_pointer_sha256']
    current=json.loads(active.read_text());cert=json.loads((root/'DEPLOYMENT_CERTIFICATE.json').read_text())
    assert current['selected_runtime']==str(root/'runtime')
    assert current['selected_policy']==cert['candidate']=='runtime_partial_add50_conviction_reserve2'
    assert current['model_identity']==cert['artifact_identity']
    assert current['production_started'] is False and current['official_uploads']==0
    return 'certified_promotion_with_original_pointer_preserved'
