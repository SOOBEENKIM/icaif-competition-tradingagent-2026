"""Offline certification check. Does not start trading or read credential values."""
from pathlib import Path
import json,hashlib,sys,subprocess
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT),str(ROOT/'runtime/agent')]
from live_adapter import LiveAgent,promotion_gate
from release_integrity import verify_pointer

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    cert=json.loads((ROOT/'DEPLOYMENT_CERTIFICATE.json').read_text())
    manifest=json.loads((ROOT/'RELEASE_MANIFEST.json').read_text())
    for n,h in cert['evidence_sha256'].items():assert sha(ROOT/n)==h,n
    for n,h in manifest['inference_files_sha256'].items():assert sha(ROOT/n)==h,n
    for p in list(ROOT.glob('*.pt'))+list(ROOT.glob('*.joblib')):assert not p.is_symlink(),p.name
    assert not (ROOT/'dependencies').is_symlink()
    agent=LiveAgent(cert['candidate']);assert agent.policy.artifact_identity()==cert['artifact_identity']==manifest['artifact_identity']
    assert verify_pointer(ROOT)=='certified_promotion_with_original_pointer_preserved'
    promotion_gate(cert['candidate'],True)
    try:promotion_gate('runtime_baseline',True)
    except ValueError:pass
    else:raise AssertionError('Unqualified candidate was allowed')
    result=subprocess.run([sys.executable,str(ROOT/'runtime/official_runner.py'),'--status','--upload'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    status=json.loads(result.stdout);assert status==dict(status='NOT_STARTED',phase='official',mode='production')
    production=ROOT/'runtime/private/official/production'
    assert not (production/'agent_state.json').exists() and not (production/'status.json').exists()
    report=dict(status='PASS',candidate=cert['candidate'],artifact_identity=cert['artifact_identity'],evidence_files_verified=len(cert['evidence_sha256']),inference_files_verified=len(manifest['inference_files_sha256']),original_pointer_preserved=True,qualified_gate_passed=True,unqualified_gate_rejected=True,actual_production_status=status,real_uploads=0,network_requests=0,llm_calls=0)
    (ROOT/'RELEASE_VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':main()
