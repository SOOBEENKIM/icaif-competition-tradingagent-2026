"""네 GPU의 실제 행렬곱·역전파를 확인하며 학습 모델은 변경하지 않습니다."""
import json
import time
from pathlib import Path
import torch

torch.set_num_threads(4)
rows = []
assert torch.cuda.device_count() == 4
for index in range(4):
    start = time.monotonic()
    device = f'cuda:{index}'
    torch.manual_seed(42)
    x = torch.randn(256, 256, device=device, requires_grad=True)
    loss = (x @ x.T).square().mean()
    loss.backward()
    torch.cuda.synchronize(index)
    reference = (x.detach().cpu() @ x.detach().cpu().T).square().mean()
    error = abs(loss.item()-reference.item()) / reference.item()
    passed = bool(torch.isfinite(x.grad).all() and error < 1e-5)
    assert passed
    rows.append({'index': index, 'name': torch.cuda.get_device_name(index),
                 'vram_bytes': torch.cuda.get_device_properties(index).total_memory,
                 'relative_error': error, 'gradient_finite': True, 'elapsed_seconds': time.monotonic()-start,
                 'status': '통과'})
    del x, loss
    torch.cuda.empty_cache()
result = {'torch': torch.__version__, 'cuda_runtime': torch.version.cuda, 'devices': rows, 'status': '4개 GPU 실제 연산 통과'}
path = Path(__file__).resolve().parent/'gpu_smoke.json'
path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
print(json.dumps(result, ensure_ascii=False, indent=2))
