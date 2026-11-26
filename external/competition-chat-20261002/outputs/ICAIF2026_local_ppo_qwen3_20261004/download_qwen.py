"""Download only public Qwen weights/tokenizer/config. Never executes remote code."""
import hashlib, json, os
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

HERE = Path(__file__).resolve().parent
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
MODEL = 'Qwen/Qwen3-0.6B'
info = HfApi().model_info(MODEL, token=False)
print('PUBLIC_MODEL_REVISION', info.sha, flush=True)
path = snapshot_download(MODEL, revision=info.sha, token=False, local_dir=HERE/'qwen3',
    allow_patterns=['*.safetensors','config.json','generation_config.json','tokenizer*','vocab.json','merges.txt','added_tokens.json','special_tokens_map.json','LICENSE'])
files = []
for p in sorted(Path(path).iterdir()):
    if p.is_file():
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024), b''): h.update(chunk)
        files.append({'name':p.name,'size':p.stat().st_size,'sha256':h.hexdigest()})
manifest = {'model':MODEL,'revision':info.sha,'provider':'local transformers','trust_remote_code':False,'files':files}
(HERE/'qwen_model_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('DOWNLOAD_COMPLETE',len(files),sum(x['size'] for x in files), flush=True)
