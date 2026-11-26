"""Enter API credentials locally; values never enter command arguments or logs."""
import getpass
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parent
folder = root / 'private'
folder.mkdir(mode=0o700, exist_ok=True)
os.chmod(folder, 0o700)
path = folder / 'runtime_secrets.json'
values = json.loads(path.read_text()) if path.exists() else {}
for name, prompt in [('CODABENCH_TOKEN', 'Homepage personal API token'),
                     ('TWELVEDATA_API_KEY', 'Twelve Data API key'),
                     ('OPENAI_API_KEY', 'OpenAI LLM API key')]:
    value = getpass.getpass(prompt + ' (hidden; Enter keeps existing value): ').strip()
    if value:
        if '\n' in value or '\r' in value:
            raise SystemExit('Invalid credential format.')
        values[name] = value
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
os.fchmod(fd, 0o600)
with os.fdopen(fd, 'w') as stream:
    json.dump(values, stream)
print(json.dumps({'status': 'PRIVATE_CONFIGURATION_SAVED',
                  'configured': {name: bool(values.get(name)) for name in
                                 ['CODABENCH_TOKEN', 'TWELVEDATA_API_KEY', 'OPENAI_API_KEY']},
                  'uploads': 0}))
