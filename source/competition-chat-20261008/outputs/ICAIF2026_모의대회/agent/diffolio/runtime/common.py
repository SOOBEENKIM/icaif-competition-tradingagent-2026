from pathlib import Path
import hashlib
H=Path(__file__).resolve().parent.parent
PARENT=H
def sha(p):
 return hashlib.sha256(Path(p).read_bytes()).hexdigest()
