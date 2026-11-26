"""불변 전체 컨테이너에서 train708 및 2023이하 회계 달력만 새 로컬 파일로 추출."""
import hashlib
import json
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent
source = base.parents[1] / 'outputs/trading-lab/challenger-pilot/data.npz'
source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
assert source_sha == 'ac9a128660a03abb243b503134e67e302fa803d161c6b6bc247d87b89b366e49'
output = base / 'train-only-accounting.npz'
assert not output.exists()
with np.load(source, allow_pickle=False) as archive:
    mask = np.asarray(archive['train'], bool); rows = np.flatnonzero(mask)
    assert len(rows) == 708
    selected = {k: archive[k][mask] for k in ('X', 'returns', 'current_open', 'calendar_index', 'decision_time', 'target_end', 'source_end')}
    assert all(str(v) < '2024-01-01' for k in ('decision_time', 'target_end', 'source_end') for v in selected[k])
    end = int(selected['calendar_index'][-1]) + 1
    selected.update({k: archive[k][:end] for k in ('calendar_dates', 'calendar_open', 'calendar_last_close', 'calendar_last_close_time')})
    assert all(str(v) < '2024-01-01' for v in selected['calendar_dates'])
    selected['original_rows'] = rows
np.savez_compressed(output, **selected)
manifest = {'source_sha256': source_sha, 'train_input_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
            'extraction_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'training_rows': 708, 'calendar_rows': end, 'max_calendar_date': str(selected['calendar_dates'][-1]),
            'max_target_end': max(map(str, selected['target_end'])),
            'scope': '전체 컨테이너 복호화 후 train만 추출. 추출2025바이트미열람 주장은 없음. 진단에는2021~23만 제공한다.'}
(base / 'train-only-manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(manifest, ensure_ascii=False))
