"""Append observable workflow events from a JSON object on stdin."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

event = json.load(sys.stdin)
for key in ('from', 'type', 'text'):
    if not isinstance(event.get(key), str) or not event[key].strip():
        raise ValueError('Required nonempty event field: ' + key)
event.setdefault('timestamp', datetime.now(timezone.utc).isoformat())
with (Path(__file__).resolve().parent / 'events.jsonl').open('a') as stream:
    stream.write(json.dumps(event, ensure_ascii=False) + '\n')
