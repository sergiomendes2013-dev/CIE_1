"""Verify the uploaded reproducibility release without changing study outputs."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
manifest=json.loads((ROOT/'MANIFEST_SHA256.json').read_text())
failed=[]
for name,want in manifest.items():
    p=ROOT/name
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=want:failed.append(name)
if failed:raise SystemExit('Missing or modified release files: '+', '.join(failed))
print(f'PASS: {len(manifest)} release-file checksums match.')
